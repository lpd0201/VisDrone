import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import C3k, C3k2


class HaarDWT(nn.Module):
    """2D Haar DWT with replicate padding for odd dimensions."""

    def forward(self, x):

        h, w = x.shape[-2:]

        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(
                x,
                (0, w % 2, 0, h % 2),
                mode="replicate"
            )

        a = x[..., 0::2, 0::2]
        b = x[..., 0::2, 1::2]
        c = x[..., 1::2, 0::2]
        d = x[..., 1::2, 1::2]

        ll = (a + b + c + d) / 2
        lh = (a + b - c - d) / 2
        hl = (a - b + c - d) / 2
        hh = (a - b - c + d) / 2

        return ll, lh, hl, hh


class HaarIDWT(nn.Module):
    """Inverse Haar DWT, matching the convention above."""

    def forward(self, ll, lh, hl, hh, output_size=None):

        a = (ll + lh + hl + hh) / 2
        b = (ll + lh - hl - hh) / 2
        c = (ll - lh + hl - hh) / 2
        d = (ll - lh - hl + hh) / 2

        B, C, H, W = ll.shape

        x = torch.stack([a, b, c, d], dim=-1)
        x = x.reshape(B, C, H, W, 2, 2)
        x = x.permute(0, 1, 2, 4, 3, 5)
        x = x.reshape(B, C, H * 2, W * 2)

        if output_size is not None:
            h, w = output_size
            x = x[..., :h, :w]

        return x


class CBCAS(nn.Module):
    def __init__(self, c1, c2, e=0.75, ls=0.5, lc=0.5):
        super().__init__()
        h = max(8, int(c2 * e))
        self.ls, self.lc = ls, lc

        self.proj = nn.ModuleList([Conv(c1, h) for _ in range(4)])
        self.direction = nn.Sequential(
            Conv(h, h, (3, 1), g=h), Conv(h, h, (1, 3), g=h))
        self.d2, self.d3 = Conv(h, h, 3, g=h, d=1), Conv(h, h, 3, g=h, d=2)
        
        self.boundary = Conv(3*h, h)
        self.context = Conv(3*h, h)

        self.s_b, self.s_c = nn.Conv2d(2, 1, 3, padding=1), nn.Conv2d(2, 1, 3, padding=1)
        self.norm, self.channel = nn.LayerNorm(h), nn.Conv1d(2, 2, 3, padding=1)

        self.fuse = Conv(2*h, c2)
        self.skip = nn.Identity() if c1 == c2 else Conv(c1, c2, act=False)
        self.gamma = nn.Parameter(torch.tensor(0.15))

        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        self.register_buffer("sx", sx)
        self.register_buffer("sy", sx.transpose(-1, -2).contiguous())

    def forward(self, x):
        xd, x2, x3, xi = [p(x) for p in self.proj]
        fd = self.direction(xd)

        c = xd.shape[1]
        gx = F.conv2d(xd, self.sx.to(xd.dtype).expand(c, 1, 3, 3), padding=1, groups=c)
        gy = F.conv2d(xd, self.sy.to(xd.dtype).expand(c, 1, 3, 3), padding=1, groups=c)
        edge = torch.sqrt(gx.square() + gy.square() + 1e-6)

        fb = self.boundary(torch.cat((fd, gx.abs(), gy.abs()), 1))
        fc = self.context(torch.cat((self.d2(x2), self.d3(x3), xi), 1))

        sb, sc = torch.softmax(torch.cat((
            self.s_b(torch.cat((edge.mean(1, keepdim=True), edge.amax(1, keepdim=True)), 1)), 
            self.s_c(torch.cat((fc.mean(1, keepdim=True), fc.amax(1, keepdim=True)), 1))), 1), 1).chunk(2, 1)

        # zb = (edge * sb).sum((2, 3)) / (sb.sum((2, 3)) + 1e-6) cũ 
        zb = (fb.abs() * sb).sum((2, 3)) / (sb.sum((2, 3)) + 1e-6)
        # zc = fc.mean((2, 3)) cũ
        zc = (fc.abs() * sc).sum((2, 3)) / (sc.sum((2, 3)) + 1e-6)
        ab, ac = torch.softmax(
            self.channel(self.norm(torch.stack((zb, zc), 1))), 1
        ).unbind(1)
        ab, ac = ab[:, :, None, None], ac[:, :, None, None]

        # gb = (1 + self.ls * (2*sb - 1)) * (1 + self.lc * (2*ab - 1))
        # gc = (1 + self.ls * (2*sc - 1)) * (1 + self.lc * (2*ac - 1))
        fb = fb * sb * ab
        fc = fc * sc * ac

        y = self.fuse(torch.cat((fb, fc), 1))
        return self.skip(x) + self.gamma * y
class WaveletDownsample(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels=None,
        alpha=0.5,
        learnable_alpha=True,
        ll_scale=0.1,
        use_act=True,
    ):
        super().__init__()

        out_channels = out_channels or in_channels * 2
        self.dwt = HaarDWT()
        self.learnable_alpha = learnable_alpha

        if learnable_alpha:
            a = torch.tensor(float(alpha)).clamp(1e-4, 1 - 1e-4)
            self.alpha_logit = nn.Parameter(torch.logit(a))
        else:
            self.register_buffer("alpha", torch.tensor(float(alpha)))

        self.ll_scale = nn.Parameter(torch.tensor(float(ll_scale)))

        self.ll_dwconv = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels,
                3, padding=1, groups=in_channels, bias=False
            ),
            nn.BatchNorm2d(in_channels),
        )

        layers = [
            nn.Conv2d(in_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]

        if use_act:
            layers.append(nn.SiLU(inplace=True))

        self.proj = nn.Sequential(*layers)

    def forward(self, x):
        h, w = x.shape[-2:]

        if h % 2 or w % 2:
            x = F.pad(
                x,
                (0, w % 2, 0, h % 2),
                mode="replicate"
            )

        ll, lh, hl, hh = self.dwt(x)

        ll = ll + self.ll_scale * self.ll_dwconv(ll)

        alpha = (
            torch.sigmoid(self.alpha_logit)
            if self.learnable_alpha else self.alpha
        )

        hh = hh * alpha.to(dtype=hh.dtype)

        out = torch.cat([ll, lh, hl, hh], dim=1)

        return self.proj(out)
