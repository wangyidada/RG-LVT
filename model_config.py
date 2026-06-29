from rg_lvt import RGLVT


def build_rg_lvt(ref_num, device=None):
    model = RGLVT(
        layers=[2, 2, 2],
        ref_num=ref_num,
        in_chans=1,
        num_classes=2,
        embed_dims=[16, 32, 48],
        num_heads=[2, 4, 6],
        mlp_ratios=[4, 2, 2],
        mlp_depconv=[True, True, True],
        sr_ratios=[4, 2, 1],
        attn_drop_rate=0.3,
        drop_rate=0.3,
    )
    if device is not None:
        model = model.to(device)
    return model
