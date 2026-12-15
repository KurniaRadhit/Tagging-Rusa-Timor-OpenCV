"""DEER-CV scale benchmark. Place next to the existing geometry_11kp.py.
Records only predictions and metrics, not video or images.
V2: manual pause between scenes and a discard-only settling period.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geometry_11kp as g  # sets MSMF environment before cv2 import

SCENES = ('near', 'medium', 'far')
EPS = 1e-6
WINDOW = 'DEER-CV Scale Benchmark'
QUIT_KEYS = (ord('q'), ord('Q'), 27)


def record(p, scene, frame_id, elapsed, w, h, distance_m):
    row = dict(scene=scene, frame_id=frame_id, timestamp_s=elapsed,
               distance_m=distance_m, width=w, height=h,
               heads=len(p['boxes']), inference_ms=p['inference_ms'])
    for name in g.GROUPS:
        row[f'{name}_status'] = p['status'][name]
        row[f'{name}_raw_reasons'] = ';'.join(p['raw_reasons'][name])
        row[f'{name}_ema_reasons'] = ';'.join(p['ema_reasons'][name])
    features = []
    if p['raw'] is not None:
        row['confidence'] = float(p['scores'][0])
        row.update(dict(zip(('bbox_x1','bbox_y1','bbox_x2','bbox_y2'), p['boxes'][0])))
        for k in range(11):
            row.update({f'K{k}_raw_x': p['raw'][k,0],
                        f'K{k}_raw_y': p['raw'][k,1],
                        f'K{k}_confidence': p['raw'][k,2],
                        f'K{k}_ema_x': p['ema'][k,0],
                        f'K{k}_ema_y': p['ema'][k,1]})
        for name in g.GROUPS:
            if p['status'][name] != 'READY':
                continue
            f = dict(scene=scene, frame_id=frame_id, group=name,
                     common_11kp=p['status']['11KP'] == 'READY')
            for source in ('raw','ema'):
                d, r = g.geometry(p[source][:,:2], name)
                f.update({f'{source}_{k}': v for k,v in (d | r).items()})
            features.append(f)
    return row, features


def analyze(log, features, expected):
    """Descriptive frame-level summaries; no claim of independent samples."""
    coverage, stats, comparisons, summaries = [], [], [], []
    for scene in SCENES:
        frames = log[log.scene == scene]
        if frames.empty:
            continue
        for group in g.GROUPS:
            count = int((frames[f'{group}_status'] == 'READY').sum())
            coverage.append(dict(scene=scene, group=group, captured=len(frames),
                                 planned=expected, ready=count,
                                 ready_pct=100*count/len(frames),
                                 common_11kp_ready=int((frames['11KP_status']=='READY').sum()),
                                 mean_inference_ms=frames.inference_ms.mean()))
    if features.empty:
        return pd.DataFrame(coverage), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for subset in ('group_ready','common_11kp'):
        base = features if subset == 'group_ready' else features[features.common_11kp]
        for group, n in g.GROUPS.items():
            group_data = base[base.group == group]
            for source in ('raw','ema'):
                keys = [f'D_{i}_{j}_px' for i,j in g.PAIRS[group]]
                keys += [f'R_{i}_{j}' for i,j in g.PAIRS[group] if (i,j)!=(0,1)]
                for key in keys:
                    column = f'{source}_{key}'
                    medians = {}
                    for scene in SCENES:
                        data = group_data.loc[group_data.scene==scene,column].dropna()
                        if data.empty:
                            continue
                        mean = float(data.mean())
                        std = float(data.std(ddof=1)) if len(data)>1 else np.nan
                        median = float(data.median())
                        medians[scene] = median
                        stats.append(dict(subset=subset, group=group, source=source,
                                          scene=scene, feature=key, n=len(data),
                                          mean=mean, median=median, std=std,
                                          cv_pct=100*std/abs(mean) if abs(mean)>EPS else np.nan,
                                          p05=data.quantile(.05), p95=data.quantile(.95)))
                    if 'medium' not in medians:
                        continue
                    ref = medians['medium']
                    for scene in ('near','far'):
                        if scene not in medians:
                            continue
                        delta = medians[scene]-ref
                        comparisons.append(dict(subset=subset,group=group,source=source,
                                                scene=scene,feature=key,medium_median=ref,
                                                scene_median=medians[scene],abs_delta=abs(delta),
                                                signed_change_pct=100*delta/abs(ref) if abs(ref)>EPS else np.nan,
                                                abs_change_pct=100*abs(delta)/abs(ref) if abs(ref)>EPS else np.nan))
    comp = pd.DataFrame(comparisons)
    if not comp.empty:
        for (subset,group,source,scene), rows in comp.groupby(['subset','group','source','scene'],sort=False):
            ratio = rows[rows.feature.str.startswith('R_')]
            dist = rows[rows.feature.str.startswith('D_')]
            d01 = dist[dist.feature=='D_0_1_px'].iloc[0]
            valid = ratio.dropna(subset=['abs_change_pct'])
            worst = valid.loc[valid.abs_change_pct.idxmax()] if not valid.empty else None
            summaries.append(dict(subset=subset,group=group,source=source,scene=scene,
                                  D01_medium_px=d01.medium_median,D01_scene_px=d01.scene_median,
                                  D01_change_pct=d01.signed_change_pct,
                                  distance_mean_abs_change_pct=dist.abs_change_pct.mean(),
                                  ratio_mean_abs_change_pct=valid.abs_change_pct.mean(),
                                  ratio_median_abs_change_pct=valid.abs_change_pct.median(),
                                  ratio_p95_abs_change_pct=valid.abs_change_pct.quantile(.95),
                                  ratio_max_abs_change_pct=valid.abs_change_pct.max(),
                                  ratio_mean_abs_delta=ratio.abs_delta.mean(),
                                  worst_ratio=worst.feature if worst is not None else '',
                                  ratios_compared=len(valid),ratios_expected=len(ratio)))
    return pd.DataFrame(coverage), pd.DataFrame(stats), comp, pd.DataFrame(summaries)


def save(out, rows, feats, expected, config):
    log = pd.DataFrame(rows)
    features = pd.DataFrame(feats)
    log.to_csv(out/'frame_log.csv', index=False)
    features.to_csv(out/'frame_features.csv', index=False)
    coverage, stats, comp, summary = analyze(log,features,expected)
    for name, table in [('coverage',coverage),('feature_stats',stats),
                        ('scale_comparison',comp),('scale_summary',summary)]:
        table.to_csv(out/f'{name}.csv',index=False)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    return coverage, stats, summary


def preview(cv2, frame, p, scene, progress):
    display = frame.copy()
    for box in p['boxes']:
        if np.isfinite(box).all():
            a,b,c,d = np.rint(box).astype(int)
            cv2.rectangle(display,(a,b),(c,d),(0,255,0) if p['status']['11KP']=='READY' else (0,180,255),2)
    if p['ema'] is not None:
        for k, point in enumerate(p['ema'][:,:2]):
            if np.isfinite(point).all():
                x,y = np.rint(point).astype(int)
                cv2.circle(display,(x,y),3,(0,255,0),-1)
    lines = [f'{scene.upper()} | {progress}',
             ' / '.join(f'{k}:{v}' for k,v in p['status'].items())]
    if p['status']['3KP']=='READY':
        d,_ = g.geometry(p['ema'][:,:2],'3KP')
        lines.append(f'D01: {d["D_0_1_px"]:.1f} px')
    else:
        lines.append('; '.join(p['raw_reasons']['3KP'] or p['ema_reasons']['3KP'] or ['WARMUP']))
    if p['status']['11KP']=='WAIT' and p['status']['3KP']=='READY':
        lines.append('; '.join(p['raw_reasons']['11KP'] or p['ema_reasons']['11KP']))
    for i, line in enumerate(lines):
        y=22+20*i
        cv2.putText(display,line,(9,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(display,line,(9,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    cv2.imshow(WINDOW,display)
    return cv2.waitKey(1)&255


def wait_transition(cv2, frame, previous, following):
    """Freeze the last frame; no capture, inference or recording while paused."""
    display = frame.copy()
    lines = [f'{previous.upper()} COMPLETE - RECORDING STOPPED',
             f'Adjust camera for {following.upper()} now.',
             'ENTER: live preview | Q / ESC: finish partial run']
    for i, line in enumerate(lines):
        y = 26 + 24*i
        cv2.putText(display, line, (9,y), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(display, line, (9,y), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (255,255,255), 1, cv2.LINE_AA)
    print(f'\nPAUSED: {previous.upper()} complete. No frames are recorded.\n'
          f'Adjust camera for {following.upper()}, then press ENTER in the preview window.', flush=True)
    cv2.imshow(WINDOW, display)
    while True:
        key = cv2.waitKey(50) & 255
        if key in QUIT_KEYS:
            raise KeyboardInterrupt
        if key in (10,13):
            return


def settle(cv2, cap, model, scene, device, seconds):
    """Read and discard all frames during countdown; keep no benchmark data."""
    state = g.State()
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError('Camera read failed during settling')
        p = g.process(model, frame, state, device)
        remaining = max(0., deadline - time.perf_counter())
        key = preview(cv2, frame, p, scene, f'SETTLING {remaining:.1f}s - DO NOT MOVE')
        if key in QUIT_KEYS:
            raise KeyboardInterrupt


def self_test():
    g.self_test()
    xy=np.array([[220,180],[300,180],[260,240],[200,150],[320,150],[160,100],[360,100],
                 [240,270],[280,270],[260,260],[260,285]],float)
    rows, feats = [], []
    for scene,scale in zip(SCENES,(1.2,1.,.8)):
        state=g.State()
        raw=np.column_stack(((xy-[260,220])*scale+[260,220],np.full(11,.95)))
        box=(np.array([140,80,380,310],float)-[260,220,260,220])*scale+[260,220,260,220]
        for i in range(20):
            ema,status,rr,er=state.update(raw,box,.95,640,480)
            p=dict(boxes=np.array([box]),scores=np.array([.95]),raw=raw,ema=ema,status=status,
                   raw_reasons=rr,ema_reasons=er,inference_ms=16.)
            row,f=record(p,scene,i,i/30,640,480,None);rows.append(row);feats.extend(f)
    cov,stats,comp,summ=analyze(pd.DataFrame(rows),pd.DataFrame(feats),20)
    assert len(cov)==9 and (cov.ready==11).all()
    assert len(summ)==24 and (summ.ratio_max_abs_change_pct<1e-9).all()
    assert np.allclose(summ.loc[summ.scene=='near','D01_change_pct'],20)
    assert np.allclose(summ.loc[summ.scene=='far','D01_change_pct'],-20)
    empty=analyze(pd.DataFrame(rows),pd.DataFrame(),20)
    assert empty[3].empty and len(empty[0])==9
    print('SCALE SELF TEST PASS: coverage, all groups, raw/EMA, common subset, +/-20% scale, invariant ratios, empty features')

    class FakeCV:
        FONT_HERSHEY_SIMPLEX = 0
        LINE_AA = 0
        def __init__(self, keys):
            self.keys = iter(keys)
            self.calls = 0
        def putText(self, *args): pass
        def imshow(self, *args): pass
        def waitKey(self, *args):
            self.calls += 1
            return next(self.keys)

    frame = np.zeros((480,640,3),dtype=np.uint8)
    fake = FakeCV([-1,32,-1,13])
    wait_transition(fake,frame,'near','medium')
    assert fake.calls == 4, 'SPACE must not bypass the pause'
    fake = FakeCV([ord('q')])
    try:
        wait_transition(fake,frame,'medium','far')
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError('Q must cancel a paused run')
    print('V2 PAUSE SELF TEST PASS: ENTER required, SPACE ignored, Q cancels')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--camera',type=int,default=1)
    parser.add_argument('--device',default='xpu')
    parser.add_argument('--model',type=Path,default=g.MODEL)
    parser.add_argument('--frames',type=int,default=300)
    parser.add_argument('--settle',type=float,default=3.0,help='Discard-only settling seconds after SPACE (default 3)')
    parser.add_argument('--distances',nargs=3,type=float,metavar=('NEAR','MEDIUM','FAR'),help='Optional measured lens-to-target distances in metres')
    args=parser.parse_args()
    if args.self_test: self_test();return
    if args.frames<g.WARMUP+1: parser.error('--frames must exceed warmup')
    if not np.isfinite(args.settle) or args.settle<0: parser.error('--settle must be finite and non-negative')
    if args.distances and (not np.isfinite(args.distances).all() or not 0<args.distances[0]<args.distances[1]<args.distances[2]):
        parser.error('--distances must be positive, increasing and finite')
    if not args.model.is_dir(): raise SystemExit(f'Model not found: {args.model}')
    import cv2
    from ultralytics import YOLO
    model=YOLO(str(args.model),task='pose')
    out=g.ROOT/'testing'/'benchmark_scale'/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    rows,feats=[],[]
    distances=dict(zip(SCENES,args.distances or [None]*3))
    config=dict(camera=args.camera,device=args.device,model=str(args.model),frames_per_scene=args.frames,
                distances_m=distances,alpha=g.ALPHA,conf=g.CONF,kp_conf=g.KP_CONF,warmup=g.WARMUP,
                track_iou=g.TRACK_IOU,min_head=g.MIN_HEAD,min_eye=g.MIN_EYE,max_roll=g.MAX_ROLL,
                edge=g.EDGE,reference='D_0_1_px',normalization_reference_scene='medium',
                opencv=cv2.__version__,completed=False,scene_metrics={},
                benchmark_version='v2',manual_pause_between_scenes=True,settling_seconds=args.settle)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_MSMF)
    if not cap.isOpened(): cap.release();raise SystemExit('Camera unavailable. Connect DroidCam Client first.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480);cap.set(cv2.CAP_PROP_FPS,30)
    config['reported_camera_fps']=cap.get(cv2.CAP_PROP_FPS)
    print('=== SCALE INVARIANCE BENCHMARK ===\nOutput:',out,flush=True)
    try:
        for scene_index,scene in enumerate(SCENES):
            state=g.State()
            print(f'\n=== {scene.upper()} ===\nAdjust distance, keep angle and zoom fixed. SPACE to record.',flush=True)
            while True:
                ok,frame=cap.read()
                if not ok or frame is None: raise RuntimeError('Camera read failed')
                p=g.process(model,frame,state,args.device)
                key=preview(cv2,frame,p,scene,'SPACE TO START')
                if key in (ord('q'),ord('Q'),27): raise KeyboardInterrupt
                if key==32: break
            print(f'Settling for {args.settle:g}s. Do not move camera; frames are discarded.',flush=True)
            settle(cv2,cap,model,scene,args.device,args.settle)
            state.reset();start=time.perf_counter();before=len(rows)
            for i in range(args.frames):
                ok,frame=cap.read()
                if not ok or frame is None: raise RuntimeError('Camera read failed')
                ts=time.perf_counter()-start
                h,w=frame.shape[:2]
                p=g.process(model,frame,state,args.device)
                row,f=record(p,scene,i,ts,w,h,distances[scene]);rows.append(row);feats.extend(f)
                key=preview(cv2,frame,p,scene,f'{i+1}/{args.frames}')
                if key in (ord('q'),ord('Q'),27): raise KeyboardInterrupt
            elapsed=time.perf_counter()-start
            config['scene_metrics'][scene]=dict(frames=len(rows)-before,duration_s=elapsed,pipeline_fps=args.frames/elapsed)
            print(f'Captured {args.frames} | {elapsed:.2f}s | {args.frames/elapsed:.2f} FPS',flush=True)
            save(out,rows,feats,args.frames,config)
            if scene_index+1<len(SCENES):
                wait_transition(cv2,frame,scene,SCENES[scene_index+1])
        config['completed']=True
    except KeyboardInterrupt:
        print('\nInterrupted; saving partial data.')
    except Exception as e:
        config['error']=str(e)
        print('\nERROR:',e)
        raise
    finally:
        cap.release();cv2.destroyAllWindows()
        if rows:
            coverage,stats,summary=save(out,rows,feats,args.frames,config)
            print('\n=== COVERAGE ===\n'+coverage.round(3).to_string(index=False))
            if not summary.empty:
                s=summary[(summary.subset=='common_11kp') & (summary.source=='ema')]
                cols=['group','scene','D01_medium_px','D01_scene_px','D01_change_pct',
                      'ratio_mean_abs_change_pct','ratio_p95_abs_change_pct','ratio_max_abs_change_pct','worst_ratio','ratios_compared']
                print('\n=== SCALE SUMMARY: EMA, COMMON 11KP ===\n'+s[cols].round(4).to_string(index=False))
                ref=stats[(stats.subset=='common_11kp') & (stats.group=='11KP') & (stats.source=='ema') & (stats.feature=='D_0_1_px')].set_index('scene')
                if all(x in ref.index for x in SCENES):
                    a,b,c=[ref.loc[x,'median'] for x in SCENES]
                    print(f'\nD01 medians near/medium/far: {a:.3f}, {b:.3f}, {c:.3f} px')
                    if not a>b>c: print('CHECK: expected decreasing image scale was not observed.')
                    elif min((a-b)/b,(b-c)/b)<.15: print('CHECK: adjacent scale separation <15% (provisional design target).')
            else: print('\nNo comparable READY features with medium reference.')
            print('\nOutput:',out)
        print('=== BENCHMARK COMPLETED ===' if config['completed'] else '=== PARTIAL BENCHMARK ===')


if __name__=='__main__': main()
