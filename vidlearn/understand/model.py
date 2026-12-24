"""A3: Verstehens-Netz. Je Bild ein Hand-Token (beide Hände + Kontext) und bis zu K Objekt-Tokens (Spuren nächst der
Hand, Lage/Bewegung relativ zur Hand + Aussehen). Aufmerksamkeit der Hand über die Objekte des Bildes, dann zeitliche
Faltung (TCN) über den Clip. Ausgaben: p(Hand hält) je Bild, p(Objekt der Handlung) je Platz und Bild."""
from __future__ import annotations

import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, ch: int, dil: int, p: float):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, 1)
        self.n = nn.GroupNorm(8, ch)
        self.d = nn.Dropout(p)

    def forward(self, x):
        return x + self.c2(self.d(torch.relu(self.n(self.c1(x)))))


def mlp(i: int, o: int, h: int | None = None) -> nn.Sequential:
    h = h or o
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class UnderstandNet(nn.Module):
    def __init__(self, f_hand: int, f_obj: int, d: int = 48, dils=(1, 2, 4, 8, 16, 1), p: float = 0.2):
        super().__init__()
        self.hand = mlp(f_hand, d)
        self.obj = mlp(f_obj, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.fuse = nn.Linear(3 * d, d)
        self.tcn = nn.Sequential(*[Block(d, dl, p) for dl in dils])
        self.head_hold = nn.Conv1d(d, 1, 1)
        self.head_obj = mlp(2 * d, 1, d)

    def forward(self, h, o, m):
        """h (B, T, Fh), o (B, T, K, Fo), m (B, T, K) Platz belegt. Gibt (logit_hold (B, T), logit_obj (B, T, K))."""
        eh = self.hand(h)  # B T d
        eo = self.obj(o)  # B T K d
        att = (self.q(eh)[:, :, None] * self.k(eo)).sum(-1) / eo.shape[-1] ** 0.5
        att = att.masked_fill(~m, -1e4)
        w = torch.softmax(att, -1) * m.any(-1, keepdim=True)
        pooled = (w[..., None] * eo).sum(2)
        mx = eo.masked_fill(~m[..., None], -1e4).max(2).values
        mx = torch.where(m.any(-1, keepdim=True), mx, torch.zeros_like(mx))
        x = self.fuse(torch.cat([eh, pooled, mx], -1))  # B T d
        ctx = self.tcn(x.transpose(1, 2))  # B d T
        hold = self.head_hold(ctx)[:, 0]
        c = ctx.transpose(1, 2)[:, :, None].expand(-1, -1, eo.shape[2], -1)
        obj = self.head_obj(torch.cat([eo, c], -1))[..., 0]
        return hold, obj


class LongAttention(nn.Module):
    """Zeitliche Aufmerksamkeit statt Faltung (Transformer). Lage nur relativ (Abzug je Bild Abstand, je Kopf anders stark),
    damit Clips länger als der Trainingsausschnitt sein dürfen."""

    def __init__(self, d: int, layers: int, heads: int, p: float):
        super().__init__()
        self.heads = heads
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("slope", torch.tensor([0.5 / 4**i for i in range(heads)]))  # Reichweite ~0,2 … 13 s

    def forward(self, x):  # B d T
        i = torch.arange(x.shape[2], device=x.device)
        bias = -(i[None] - i[:, None]).abs()[None] * self.slope[:, None, None]
        return self.enc(x.transpose(1, 2), mask=bias.repeat(x.shape[0], 1, 1)).transpose(1, 2)


DEEP = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 1)
SIZES = {"klein": dict(d=24), "standard": dict(d=48), "gross": dict(d=96), "sehr_gross": dict(d=192),
         "tief": dict(d=96, dils=DEEP), "transformer": dict(d=128)}  # fmt: skip


def make_net(size: str, f_hand: int, f_obj: int) -> UnderstandNet:
    net = UnderstandNet(f_hand, f_obj, **SIZES[size])
    if size == "transformer":
        net.tcn = LongAttention(SIZES[size]["d"], layers=4, heads=4, p=0.2)
    return net
