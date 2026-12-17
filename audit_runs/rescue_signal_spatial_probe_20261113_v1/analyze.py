"""Spatial mechanism check; no sign/threshold fitting or head selection."""
import csv
import json
import numpy as np
from rescue_common import ROOT,read,write,sha


def main():
    gate=read(ROOT/'features/SPATIAL_CALIBRATION.json');assert gate['passed']
    states=read(ROOT/'STATES.json')['rows'];rows=[];maps={}
    # Calibration receipt exists before we join known outcome-selected labels.
    labels={x['state_id']:x for x in read(ROOT/'LABELS.json')['rows']}
    views=('head','left','right')
    for state in states:
        folder=ROOT/'features'/state['state_id'];receipt=read(folder/'COMPLETE.json')
        assert sha(folder/'FEATURES.npz')==receipt['features_sha256']
        with np.load(folder/'FEATURES.npz') as saved:f={k:saved[k].copy() for k in saved}
        label=labels[state['state_id']]
        a=f['attention_mean_map'].reshape(-1);valid=f['valid_map'].astype(bool).reshape(-1)
        novelty=f['novelty_map'].reshape(-1)
        shuffled=f['shuffle_enrichment'].reshape(32,3)
        actual=f['enrichment_by_view'].reshape(3)
        result=dict(state_id=state['state_id'],task=label['task'],index=state['index'],delta_sr=label['delta_sr'],
             attention_cv=float(np.std(a)/max(np.mean(a),1e-12)),world_mass_mean=float(f['world_mass'].mean()),
             novelty_mean=float(novelty[valid].mean()),valid_fraction=float(valid.mean()))
        for i,v in enumerate(views):
            result['enrichment_'+v]=float(actual[i])
            result['shuffle_mean_'+v]=float(shuffled[:,i].mean())
            result['shuffle_std_'+v]=float(shuffled[:,i].std())
            result['shuffle_percentile_'+v]=float(((shuffled[:,i]<actual[i]).sum()+.5*(shuffled[:,i]==actual[i]).sum())/32.)
        rows.append(result);maps[state['state_id']]=f
    out=ROOT/'results';out.mkdir(exist_ok=True)
    write(out/'SPATIAL_RESULTS.json',dict(rows=rows,calibration_sha256=sha(ROOT/'features/SPATIAL_CALIBRATION.json'),
          interpretation='Exploratory spatial readout; within-image permutations are calibration controls, not independent samples or SR evidence'))
    with (out/'spatial_features.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 空间世界信号：12状态机制探索','',
       '新信息是动作关注的空间位置与局部视觉变化是否对应。12个位置由既有结果选定（2救回、6有害、4不变）；无新rollout，无独立验证，未训练阈值或组合器。',
       '已先完成同图零事件、合成位移、视图边界和空间打乱校准，再联接收益标签。上一观测仅提供V0；当前仅执行common33，无完整预算后缀。',
       'novelty是V0在同相机3×3邻域匹配的残差，不是物体检测、物理光流或未来预测误差。正富集表示关注区的匹配残差高于该相机平均；不预设升预算方向。',
       'shuffle分位是同一图的空间排列诊断，32个排列不是32个独立环境样本，不报告显著性。','',
       '|位置|收益|注意力CV|平均novelty|head富集|left富集|right富集|head/left/right置乱分位|',
       '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        name=r['state_id'].rsplit('_',1)[0]
        lines.append('|'+name+'|'+str(r['delta_sr'])+'|'+f"{r['attention_cv']:.3f}|{r['novelty_mean']:.5g}|"+
            '|'.join(f"{r['enrichment_'+v]:.5g}" for v in views)+'|'+
            '/'.join(f"{r['shuffle_percentile_'+v]:.2f}" for v in views)+'|')
    lines+=['','机制比较重点：mug8 p6 vs mug9 p6；handover p1 vs p5/p21；mug3 p32有害位置。地图和真实/置乱读出应先帮助判断新测量捕捉了什么，再设计后续信号。不能因单例分开就报告动态策略有效。','']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines))
    # Optional visualization is separate from the numeric/calibration result.
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        chosen=[s for s in states if s['state_id'].startswith(('hanging_mug_0008_p0006','hanging_mug_0009_p0006','hanging_mug_0003_p0032','handover_block_0003_p0001'))]
        fig,axs=plt.subplots(len(chosen),3,figsize=(10,3*len(chosen)),constrained_layout=True)
        for i,s in enumerate(chosen):
            f=maps[s['state_id']]
            with np.load(s['current']['path']) as raw:im=raw['input_image'][0].transpose(1,2,0).astype(float)
            im=(im+1)/2 if im.min()<0 else im
            axs[i,0].imshow(np.clip(im,0,1));axs[i,0].set_title(s['state_id'].rsplit('_',1)[0],fontsize=8)
            for j,k in [(1,'attention_mean_map'),(2,'novelty_map')]:
                z=f[k][0];h=axs[i,j].imshow(z,cmap='viridis');fig.colorbar(h,ax=axs[i,j],shrink=.65)
                axs[i,j].set_title(k);axs[i,j].axhline(7.5,color='white',linewidth=.7)
                axs[i,j].plot([4.5,4.5],[7.5,11.5],color='white',linewidth=.7)
            for ax in axs[i]:ax.set_xticks([]);ax.set_yticks([])
        fig.savefig(out/'SPATIAL_MAPS.png',dpi=150);plt.close(fig)
    except ImportError as e:
        write(out/'PLOT_UNAVAILABLE.json',dict(error=str(e)))
    write(out/'COMPLETE.json',dict(states=len(rows),results_sha256=sha(out/'SPATIAL_RESULTS.json')))
    print('SPATIAL_ANALYSIS_COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
