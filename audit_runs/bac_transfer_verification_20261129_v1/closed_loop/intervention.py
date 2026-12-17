"""Add identical branch indices at two different denoising timesteps after BUA."""
from bac_workload import KINDS, digest_mask, workload_for_arm

ARMS = ("author_terminal", "matched_plus_step2")


def entries(entry):
    original = workload_for_arm("bac75", entry)
    post = entry["mask"]
    missing = [branch for branch, skip in enumerate(post[-1]) if skip]
    assert missing and all(post[1]) and len(post[-1]) == 90
    extra = {kind: sum(b % 3 == i for b in missing) for i, kind in enumerate(KINDS)}
    outputs = {}
    for arm, step in zip(ARMS, (9, 1)):
        mask = [list(row) for row in post]
        for b in missing:
            assert mask[step][b]
            mask[step][b] = False
        measured = {k: sum(row[i::3].count(False) for row in mask) for i,k in enumerate(KINDS)}
        assert measured == {k:n+extra[k] for k,n in original["refreshed_by_kind"].items()}
        work = dict(original, mask_sha256=digest_mask(mask), refreshed_submodules=sum(measured.values()),
                    refreshed_by_kind=measured, intervention_added_submodules=len(missing),
                    parent_post_bua_mask_sha256=original["mask_sha256"])
        outputs[arm] = dict(mask=mask, workload=work)
    assert outputs[ARMS[0]]["workload"]["refreshed_by_kind"] == outputs[ARMS[1]]["workload"]["refreshed_by_kind"]
    for b in range(90):
        assert sum(r[b] for r in outputs[ARMS[0]]["mask"]) == sum(r[b] for r in outputs[ARMS[1]]["mask"])
    return outputs
