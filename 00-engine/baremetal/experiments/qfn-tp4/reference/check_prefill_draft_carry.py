"""Join stock post-MoE owner rows to the replicated carry and the first draft call."""
import hashlib

from check_prefill_expert_residual import checked_file

ROW = 4 * 2560 * 4


def validate(collectives, residual, handoff_folder, handoff, length):
    if residual["prompt_length"] != length or not residual["units"] or not handoff["windows"]:
        raise ValueError("Missing final draft collective or prefill handoff")
    last = residual["units"][-1]
    pos, rows = last["position"], last["rows"]
    window = handoff["windows"][-1]
    if (pos < 0 or rows < 12 or pos + rows != length or
            window["position"] + window["rows"] != length or
            handoff["chained_positions"] != [length, length+1]):
        raise ValueError("Final draft collective and handoff disagree on the last row")
    token = length-1
    owners = [rank for rank in range(4) if not last["own_rows"] or
              pos+rows*rank//4 <= token < pos+rows*(rank+1)//4]
    row = None
    for rank in owners:
        data = checked_file(collectives, residual, f"r{rank}-p{pos}-after")
        if len(data) != 2*ROW or (row is not None and data[ROW:] != row):
            raise ValueError("Stock producers disagree on the final expert residual")
        row = data[ROW:]
    if row is None:
        raise ValueError("The final expert residual has no producer")
    for rank in range(4):
        for at, field in ((window["position"], "carry"), (length, "chain-input")):
            if checked_file(handoff_folder, handoff, f"r{rank}-p{at}-{field}") != row:
                raise ValueError(f"Final expert residual differs from {field} on rank {rank}")
    return dict(token=token, producer_ranks=owners, carry_ranks=[0,1,2,3],
                row_bytes=ROW, row_sha256=hashlib.sha256(row).hexdigest())
