"""Stage the verified draft attention weights and the observed PF2 tile dispatches."""
import hashlib

DOWN = "_ZN5flash9k_hcd_pf2EPK5uint4PK13__nv_bfloat16PKfPfiS8_PyS9_"
FX = "_ZN5flash9k_fx_to_fEPyPfm"
MID = "_ZN5flash11k_hc_mid_pfEPKfS1_P6__halfPfS4_"
UP = "_ZN5flash9k_hcu_pf2EPK5uint4PK6__halfS5_PKfS7_PK13__nv_bfloat16PS8_PS3_i"
WEIGHT_BYTES = 6_894_080
WEIGHT_HASH = "b477b9e60203f6b395978e5773dfcb64c62a171ecac05ab33c344965ed683d9d"


def install(build, weights, capture, stock, projections, gather=False):
    from check_prefill_mixer import validate_mixer

    if stock.get("prefill_mixer_errors"):
        raise ValueError("Stock draft mixer observation failed")
    raw = weights.read_bytes()
    if len(raw) != WEIGHT_BYTES or hashlib.sha256(raw).hexdigest() != WEIGHT_HASH:
        raise ValueError("Draft attention mixer weight pack differs from the stock loader")

    # These are the exact SM86 programs reused from the parent target image.
    pins = {
        "bp_down.sass": "e407e29f2f223a9c20139a7397d69268879dded9561239315e2aa1a710b0dfdd",
        "bp_fx.sass": "3942dda717509d2f402d59461c6d708f329dd7ffa198a305a40b3d7f030e5d3c",
        "bp_fx_cb2.bin": "d41675a92ae2c3ad9d9d9e3ca9a8075311ecde8bf892b5c261711d7689f3d48e",
        "bp_mid.sass": "5926053e23d9dfc4faf3b2ac9bce78f3ae2bbc4814fc32fb6557f720b55df5b1",
        "bp_up.sass": "00106275c77d585e5d1e7cace0a514df3cd1ca6507cacd662443e7a5b21517b9",
    }
    if gather:
        pins["bp_recast.sass"] = "5f43fe58c0b67c347b501a798116ddad2edb4a3c79f923d9350bf270616b951c"
    for filename, digest in pins.items():
        if hashlib.sha256((build/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected stock mixer executable or constant in {filename}")

    lines = []
    gather_lines = []
    for case, report in enumerate(projections):
        name = f"rank-{case}"
        observed = validate_mixer(capture/(name+"-mixer"), report)
        if observed != stock["cases"][name].get("prefill_mixer"):
            raise ValueError(f"Mixer observation changed for {name}")
        if gather:
            from prefill_gather import window_plan
            for start,owner,offset,rows in window_plan(observed["tiles"],report["prompt_rows"]):
                gather_lines.append(f"    dd {case},{start},{owner},{offset},{rows}")
        for tile in observed["tiles"]:
            pos, rows = tile["position"], tile["rows"]
            window, offset = divmod(pos, 512)
            if offset + rows > 512:
                raise ValueError(f"Mixer tile crosses a guest window at {pos}")
            fixed = tile["family"] == "pf2-fixed-point"
            symbols = [op["kernel"] for op in tile["launches"]]
            if symbols != ([DOWN, FX, FX, MID, UP] if fixed else [DOWN, MID, UP]):
                raise ValueError(f"Unsupported draft mixer sequence at {name}, row {pos}")
            up_y = tile["launches"][-1]["grid"][1]
            fields = tile["fields"]
            flags = int(fixed) | (2 if "inj" in fields else 0) | (4 if "xh" in fields else 0)
            lines.append(f"    dd {case},{window*512},{tile['rank']},{rows},{flags},{up_y}")
            lines.append(f"    dq PC_COMBINED+{offset*40960},BP_INJ+{offset*16},"
                         f"BP_X+{offset*5120},BP_XH+{offset*5120}")
    (build/"pm_plan.inc").write_text("\n".join(lines)+"\n")
    (build/"pm_weights.bin").write_bytes(raw)
    if gather:
        (build/"pg_plan.inc").write_text("\n".join(gather_lines)+"\n")
