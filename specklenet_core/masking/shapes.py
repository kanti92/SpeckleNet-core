#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Geometry of the masks: the polar grid of a frame, the working field (an annulus around the star),
    annuli at random radii that wrap around the radial range, arcs of annuli, wedges, square patches
    and the centre disc of a patch. Everything here is a pure function of the frame size and of the
    random numbers it is given, so the same code serves the training masks, the stratified inference
    passes and the tests. The star sits at ``vip_hci.var.frame_center`` (H // 2, W // 2), the centre convention of VIP
    for every frame size, and radii are measured in pixels from it.
"""

import math

import torch

GOLDEN = 0.6180339887498949  # fractional part of the golden ratio, the angular step that never repeats


def polar_grid(size, device=None):
    """Radius (px) and position angle (turns in [0, 1)) of every pixel of a square frame.

    Parameters
    ----------
    size : int or (int, int)
        Side of the frame, or (H, W).

    Returns
    -------
    radius, theta : torch.Tensor (H, W) float32
    """
    H, W = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    cy, cx = H // 2, W // 2  # vip_hci.var.frame_center: H/2 for even sides, (H-1)/2 for odd ones
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32, device=device),
                            torch.arange(W, dtype=torch.float32, device=device), indexing="ij")
    radius = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    theta = (torch.atan2(yy - cy, xx - cx) / (2.0 * math.pi)) % 1.0
    return radius, theta


def annulus_field(size, r_in, r_out, device=None):
    """Boolean (H, W) working field: ``r_in <= r < r_out`` from the frame centre."""
    radius, _ = polar_grid(size, device)
    return (radius >= float(r_in)) & (radius < float(r_out))


def centre_disc_mask(size, radius):
    """Boolean (size, size) disc of the given radius (px) at the centre of a patch, the region hidden
    from the patch networks (U-Net++, ConStruct) and reconstructed by them."""
    r, _ = polar_grid(int(size))
    return r < float(radius)


def n_rings(length, width, gap, ratio, n_sharing=1):
    """Number of annuli of ``width`` that hide a fraction ``ratio`` of a radial range of ``length``,
    capped so that they fit with ``gap`` between consecutive ones when the range is closed on itself.
    ``n_sharing`` = 2 for the complementary layout (consecutive annuli alternate between the two bands,
    the count is per band and the layout holds twice as many)."""
    n_max = int((float(length) + 1e-6) // (float(width) + float(gap)))
    n = int(round(float(ratio) * float(length) / float(width))) * int(n_sharing)
    n = max(int(n_sharing), (min(n, n_max) // int(n_sharing)) * int(n_sharing))
    if n * (float(width) + float(gap)) > float(length) + 1e-6:
        raise ValueError(f"{n} annuli of {width} px with gaps of {gap} px do not fit in a range of {length:.1f} px")
    return n


def cyclic_ring_starts(batch, n, length, width, gap, generator=None, phase=None, gaps_u=None):
    """Inner radii of ``n`` annuli laid out on a radial range closed on itself.

    The range of ``length`` px is treated as a circle: the slack ``length - n (width + gap)`` is split at
    random between the ``n`` gaps and the whole layout is turned by a random phase, so every radius is
    hidden with the same probability ``n width / length`` (an annulus that leaves the outer edge comes
    back at the inner one). ``phase`` (B,) in [0, 1) replaces the random phase (the stratified inference
    passes) and ``gaps_u`` (B, >= n - 1) in [0, 1) the random split of the slack (kept over the passes,
    so that the layout only turns).

    Returns
    -------
    torch.Tensor (B, n) of offsets from the inner radius, in [0, length).
    """
    L, w, g = float(length), float(width), float(gap)
    slack = max(L - n * (w + g), 0.0)
    if n > 1:
        u = torch.rand(batch, n - 1, generator=generator) if gaps_u is None else gaps_u[:batch, : n - 1].float()
        cuts = u.sort(dim=1).values * slack
        extra = torch.cat([torch.zeros(batch, 1), cuts], dim=1)
    else:
        extra = torch.zeros(batch, 1)
    ph = torch.rand(batch, 1, generator=generator) if phase is None else phase.reshape(batch, 1).float()
    return (ph * L + extra + torch.arange(n, dtype=torch.float32)[None] * (w + g)) % L


def arc_hit(radius, theta, frac, angle, n_arcs=1, arc_min_px=16.0):
    """Pixels inside ``n_arcs`` equally spaced arcs of angular fraction ``frac`` starting at ``angle``.

    Parameters
    ----------
    radius, theta : (H, W)
    frac, angle : (B,) fractions of a turn
    n_arcs : int
        One arc, or several spread evenly around the circle (2 = diametrically opposite).
    arc_min_px : float
        An arc is never shorter than this length at any radius, so a companion fits in it; near the
        star the arc widens to the whole circle.

    Returns
    -------
    torch.BoolTensor (B, H, W)
    """
    r = radius.clamp_min(1e-3)
    f = torch.maximum(frac[:, None, None], (float(arc_min_px) / (2.0 * math.pi * r))[None]).clamp(max=1.0)
    hit = torch.zeros(frac.shape[0], *radius.shape, dtype=torch.bool, device=radius.device)
    for j in range(int(n_arcs)):
        d = (theta[None] - angle[:, None, None] - j / float(n_arcs)) % 1.0
        hit |= d < f
    return hit


def rings_to_pixels(radius, r_in, r_out, starts, width, arcs=None):
    """Pixel mask (B, H, W) of annuli given by their offsets ``starts`` (B, n) from ``r_in``.

    The annuli wrap around the range (an annulus crossing ``r_out`` continues from ``r_in``). ``arcs`` =
    ``(frac (B, n), angle (B, n), n_arcs, arc_min_px, theta)`` keeps only an arc of every annulus."""
    L = float(r_out) - float(r_in)
    rel = (radius - float(r_in))[None]
    field = ((radius >= float(r_in)) & (radius < float(r_out)))[None]
    out = torch.zeros(starts.shape[0], *radius.shape, dtype=torch.bool, device=radius.device)
    for j in range(starts.shape[1]):  # one annulus at a time: (B, H, W) temporaries only
        ring = (((rel - starts[:, j, None, None]) % L) < float(width)) & field
        if arcs is not None:
            frac, angle, n_arcs, arc_min, theta = arcs
            ring &= arc_hit(radius, theta, frac[:, j], angle[:, j], n_arcs, arc_min)
        out |= ring
    return out


def wedge_pixels(radius, theta, r_in, r_out, frac, angle, n_arcs=1, arc_min_px=16.0):
    """Pixel mask (B, H, W) of a sector of angular fraction ``frac`` (B,) at ``angle`` (B,), at every
    radius of the working field."""
    field = ((radius >= float(r_in)) & (radius < float(r_out)))[None]
    return arc_hit(radius, theta, frac, angle, n_arcs, arc_min_px) & field


def patch_grid(size, patch_px):
    """Number of patch rows and columns that cover a frame (a partial patch at the edge counts)."""
    H, W = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    P = int(patch_px)
    return -(-H // P), -(-W // P)


def patches_to_pixels(token_mask, patch_px, size):
    """(B, ..., h, w) patch mask -> (B, ..., H, W) pixel mask, cropped to the frame."""
    H, W = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    P = int(patch_px)
    m = token_mask.repeat_interleave(P, dim=-2).repeat_interleave(P, dim=-1)
    return m[..., :H, :W]


def freeform_pixels(radius, theta, valid, target, width, generator=None):
    """One free-form mask (H, W) inside ``valid``: random blobs, brush strokes, arcs of annuli and rotated
    rectangles, added one at a time until a fraction ``target`` of the field is hidden.

    The sizes of the primitives scale with ``width`` (the PSF width), so the same draw serves any frame
    size. Every random number comes from ``generator``.
    """
    H, W = radius.shape
    cy, cx = H // 2, W // 2
    yy = torch.arange(H, dtype=torch.float32)[:, None] - cy
    xx = torch.arange(W, dtype=torch.float32)[None, :] - cx
    r_lo, r_hi = float(radius[valid].min()), float(radius[valid].max())
    n_valid, w = float(valid.sum()), float(width)
    m = torch.zeros(H, W, dtype=torch.bool)

    def u(lo, hi, n=()):
        return lo + (hi - lo) * torch.rand(n, generator=generator)

    for _ in range(200):  # each primitive hides at least one pixel of a non-empty field, almost surely
        if float((m & valid).sum()) >= target * n_valid:
            break
        kind = int(torch.randint(0, 4, (1,), generator=generator))
        a, rp = float(u(0.0, 2.0 * math.pi)), float(u(r_lo, r_hi))
        py, px = rp * math.sin(a), rp * math.cos(a)
        if kind == 0:  # a blob: a disc whose edge is perturbed by smooth noise
            rad = float(u(0.75 * w, 2.5 * w))
            s = max(2, int(float(u(2.0, 5.0))))
            noise = torch.randn(1, 1, -(-H // s), -(-W // s), generator=generator)
            f = torch.nn.functional.interpolate(noise, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            f = f / f.std().clamp_min(1e-6)
            m |= torch.sqrt((yy - py) ** 2 + (xx - px) ** 2) < rad * (1.0 + 0.375 * f)
        elif kind == 1:  # a brush stroke: a random walk drawn with a random width
            n_seg = int(torch.randint(20, 60, (1,), generator=generator))
            ang = u(0.0, 2.0 * math.pi, (n_seg,)).repeat_interleave(3)
            ys = (cy + py + torch.cumsum(torch.sin(ang), 0)).clamp(0, H - 1).long()
            xs = (cx + px + torch.cumsum(torch.cos(ang), 0)).clamp(0, W - 1).long()
            k = 2 * max(1, int(float(u(0.125 * w, 0.5 * w)))) + 1
            y0, y1 = max(0, int(ys.min()) - k), min(H, int(ys.max()) + k + 1)  # dilate the stroke's box only
            x0, x1 = max(0, int(xs.min()) - k), min(W, int(xs.max()) + k + 1)
            line = torch.zeros(1, 1, y1 - y0, x1 - x0)
            line[0, 0, ys - y0, xs - x0] = 1.0
            pool = torch.nn.functional.max_pool2d  # a square dilation, done as two separable passes
            line = pool(pool(line, (1, k), stride=1, padding=(0, k // 2)), (k, 1), stride=1, padding=(k // 2, 0))
            m[y0:y1, x0:x1] |= line[0, 0] > 0
        elif kind == 2:  # an arc of an annulus
            r0, aw = float(u(r_lo, r_hi)), float(u(0.5 * w, 1.5 * w))
            t0, span = float(u(0.0, 1.0)), float(u(0.08, 0.72))
            m |= ((radius - r0).abs() < aw / 2.0) & (((theta - t0) % 1.0) < span)
        else:  # a rotated rectangle
            rot, ha, hb = float(u(0.0, math.pi)), float(u(0.5 * w, 2.75 * w)), float(u(0.4 * w, 1.25 * w))
            du, dv = xx - px, yy - py
            m |= ((du * math.cos(rot) + dv * math.sin(rot)).abs() < ha) & \
                 ((-du * math.sin(rot) + dv * math.cos(rot)).abs() < hb)
    return m & valid
