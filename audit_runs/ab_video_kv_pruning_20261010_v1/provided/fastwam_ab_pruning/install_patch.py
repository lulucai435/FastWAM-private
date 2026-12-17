"""One-time, defensive install in a copy/experimental FastWAM checkout.

Usage: python install_patch.py /path/to/FastWAM

Expects the upstream MoT tensor inference path. It makes .pre_ab_bak copies.
If the user's fork differs, do NOT force it: integrate the README snippets manually.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def replace_once(source: str, old: str, new: str, path: Path) -> str:
    n=source.count(old)
    if n!=1:
        raise RuntimeError(f'{path}: expected exactly one insertion point, found {n}')
    return source.replace(old,new,1)


def patch(repo: Path):
    wd=repo/'src/fastwam/models/wan22'
    src=Path(__file__).resolve().parent/'ab_select.py'
    mot=wd/'mot.py'
    fast=wd/'fastwam.py'
    for p in [src,mot,fast]:
        if not p.is_file(): raise FileNotFoundError(p)
    if (wd/'ab_select.py').exists():
        raise FileExistsError(f'{wd/"ab_select.py"} exists; use an isolated clean checkout')
    m=mot.read_text();f=fast.read_text()
    m_old='''            mixed = flash_attention(
                q=q_action,
                k=torch.cat([video_cache_k[layer_idx], k_action], dim=1),
                v=torch.cat([video_cache_v[layer_idx], v_action], dim=1),
                num_heads=self.num_heads,
                ctx_mask=action_attention_mask.to(device=q_action.device),
            )'''
    m_new='''            # A/B experimental hook: observation-specific masks computed once after prefill.
            # Leave original full attention untouched when no selector is attached.
            _collector = getattr(self, "_ab_query_collector", None)
            if _collector is not None:
                _collector.add(layer_idx, q_action)  # dense calibration only
            _selector = getattr(self, "_ab_selector", None)
            if _selector is None:
                mixed = flash_attention(
                    q=q_action,
                    k=torch.cat([video_cache_k[layer_idx], k_action], dim=1),
                    v=torch.cat([video_cache_v[layer_idx], v_action], dim=1),
                    num_heads=self.num_heads,
                    ctx_mask=action_attention_mask.to(device=q_action.device),
                )
            else:
                mixed = _selector.attend(
                    layer_idx, q_action, k_action, v_action,
                    video_cache_k[layer_idx], video_cache_v[layer_idx],
                    action_attention_mask,
                )'''
    f_old='''        if compile_action_infer:
            # Inductor reduce-overhead may return graph-owned buffers that are overwritten on replay.
            video_cache_k = [cache.clone() for cache in video_cache_k]
            video_cache_v = [cache.clone() for cache in video_cache_v]
'''
    f_new=f_old+'''
        # Experiment-only A/B selector: prefill remains FULL; select Video K/V once.
        _ab_selector = getattr(self.mot, "_ab_selector", None)
        _ab_collector = getattr(self.mot, "_ab_query_collector", None)
        if _ab_selector is not None or _ab_collector is not None:
            if compile_action_infer:
                raise RuntimeError("A/B diagnostic requires compile_action_infer=False")
            if _ab_selector is not None:
                _ab_selector.prepare(video_cache_k, video_cache_v)
'''
    patched_m=replace_once(m,m_old,m_new,mot)
    patched_f=replace_once(f,f_old,f_new,fast)
    # Write only after ALL checks pass.
    for p in [mot,fast]:
        bak=p.with_suffix(p.suffix+'.pre_ab_bak')
        if bak.exists(): raise FileExistsError(f'Existing backup: {bak}')
    shutil.copy2(mot,mot.with_suffix(mot.suffix+'.pre_ab_bak'))
    shutil.copy2(fast,fast.with_suffix(fast.suffix+'.pre_ab_bak'))
    shutil.copy2(src,wd/'ab_select.py')
    mot.write_text(patched_m)
    fast.write_text(patched_f)
    print(f'Installed A/B hook into {wd}. Reversible backups: *.pre_ab_bak')

if __name__=='__main__':
    if len(sys.argv)!=2: raise SystemExit('Usage: python install_patch.py /path/to/FastWAM')
    patch(Path(sys.argv[1]).resolve())
