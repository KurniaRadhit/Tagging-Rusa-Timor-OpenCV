"""DEER-CV: live geometry preview and session-based offline video extraction.
Run --help for options. No identity prediction or automatic labeling.
"""
import os
os.environ['OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS'] = '0'

import argparse
import csv
import math
import time
from collections import Counter, deque
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'deployment/DEER_11KP_V1/models/deer_11kp_v1_openvino_model'
GROUPS = {'3KP': 3, '5KP': 5, '11KP': 11}
NAMES = ['right_eye', 'left_eye', 'nose', 'right_earbase', 'left_earbase',
         'right_earend', 'left_earend', 'mouth_end_right', 'mouth_end_left',
         'upper_jaw', 'lower_jaw']
CONF, KP_CONF, ALPHA = .65, .50, .35
WARMUP, TRACK_IOU = 10, .50
MIN_HEAD, MIN_EYE, MAX_ROLL, EDGE = 100., 30., 20., 3.
PAIRS = {g: list(combinations(range(n), 2)) for g, n in GROUPS.items()}


def kp_valid(kp, w, h):
    return (np.isfinite(kp).all(axis=1) & (kp[:, 2] >= KP_CONF)
            & (kp[:, 0] >= 0) & (kp[:, 0] < w)
            & (kp[:, 1] >= 0) & (kp[:, 1] < h)
            & np.any(kp[:, :2] != 0, axis=1))


def gate(kp, box, score, w, h):
    valid = kp_valid(kp, w, h)
    reasons = []
    x1, y1, x2, y2 = box
    if not np.isfinite(box).all() or not np.isfinite(score):
        reasons.append('INVALID BOX/SCORE')
    if score < CONF:
        reasons.append('LOW DET CONF')
    if x2-x1 < MIN_HEAD or y2-y1 < MIN_HEAD:
        reasons.append('HEAD TOO SMALL')
    if x1 <= EDGE or y1 <= EDGE or x2 >= w-EDGE or y2 >= h-EDGE:
        reasons.append('HEAD AT EDGE')
    if not valid[:3].all():
        reasons.append('CORE KP MISSING')
    else:
        v = kp[1, :2] - kp[0, :2]
        d = float(np.linalg.norm(v))
        if d < MIN_EYE:
            reasons.append('EYES TOO CLOSE')
        if d > 1e-9:
            roll = abs(math.degrees(math.atan2(v[1], v[0])))
            if roll > MAX_ROLL:
                reasons.append('HEAD TILTED')
            axis = v/d
            nose = kp[2, :2]-kp[0, :2]
            projection = float(nose @ axis/d)
            depth = float(nose @ np.array([-axis[1], axis[0]])/d)
            if not (.15 <= projection <= .85 and .25 <= depth <= 2.5):
                reasons.append('POSE CHECK')
    return {g: reasons + ([] if valid[:n].all() else ['KP INCOMPLETE'])
            for g, n in GROUPS.items()}


def iou(a, b):
    inter = np.prod(np.maximum(np.minimum(a[2:], b[2:])-
                               np.maximum(a[:2], b[:2]), 0))
    aa, bb = np.prod(a[2:]-a[:2]), np.prod(b[2:]-b[:2])
    return float(inter/max(aa+bb-inter, 1e-9))


def geometry(xy, group):
    """Return pixel distances and dimensionless ratios, excluding R_0_1."""
    n = GROUPS[group]
    xy = np.asarray(xy, dtype=float)[:n]
    if xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError('Incomplete coordinates')
    ref = float(np.linalg.norm(xy[0]-xy[1]))
    if ref <= 1e-9:
        raise ValueError('Zero reference distance')
    distances, ratios = {}, {}
    for i, j in PAIRS[group]:
        d = float(np.linalg.norm(xy[i]-xy[j]))
        distances[f'D_{i}_{j}_px'] = d
        if (i, j) != (0, 1):
            ratios[f'R_{i}_{j}'] = d/ref
    return distances, ratios


class State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.xy = np.full((11, 2), np.nan)
        self.box = None
        self.streak = dict.fromkeys(GROUPS, 0)

    def update(self, raw, box, score, w, h):
        raw_reasons = gate(raw, box, score, w, h)
        if raw_reasons['3KP']:
            self.reset()
        else:
            if self.box is not None and iou(self.box, box) < TRACK_IOU:
                self.reset()
            allowed = np.zeros(11, dtype=bool)
            for g, n in GROUPS.items():
                if not raw_reasons[g]:
                    allowed[:n] = True
            for k in range(11):
                if not allowed[k]:
                    self.xy[k] = np.nan
                elif np.isfinite(self.xy[k]).all():
                    self.xy[k] = ALPHA*raw[k, :2] + (1-ALPHA)*self.xy[k]
                else:
                    self.xy[k] = raw[k, :2]
            self.box = box.copy()
        smooth = raw.copy()
        smooth[:, :2] = self.xy
        ema_reasons = gate(smooth, box, score, w, h)
        status = {}
        for g in GROUPS:
            usable = not raw_reasons[g] and not ema_reasons[g]
            self.streak[g] = min(WARMUP, self.streak[g]+1) if usable else 0
            status[g] = ('READY' if self.streak[g] >= WARMUP else
                         'WARMUP' if usable else 'WAIT')
        return smooth, status, raw_reasons, ema_reasons


def process(model, frame, state, device):
    h, w = frame.shape[:2]
    r = model.predict(source=frame, imgsz=640, conf=CONF, rect=False,
                      device=device, verbose=False, save=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    scores = r.boxes.conf.cpu().numpy()
    kps = (r.keypoints.data.cpu().numpy() if r.keypoints is not None
           else np.empty((0, 11, 3)))
    if len(boxes) != 1 or kps.shape != (1, 11, 3):
        state.reset()
        reason = ('NO DETECTION' if len(boxes) == 0 else
                  'MULTIPLE HEADS' if len(boxes) > 1 else 'INVALID KP OUTPUT')
        return dict(boxes=boxes, scores=scores, raw=None, ema=None,
                    status=dict.fromkeys(GROUPS, 'WAIT'),
                    raw_reasons={g: [reason] for g in GROUPS},
                    ema_reasons={g: [reason] for g in GROUPS},
                    inference_ms=r.speed['inference'])
    raw = kps[0].astype(float)
    smooth, status, rr, er = state.update(raw, boxes[0], scores[0], w, h)
    return dict(boxes=boxes, scores=scores, raw=raw, ema=smooth,
                status=status, raw_reasons=rr, ema_reasons=er,
                inference_ms=r.speed['inference'])


def live(cv2, model, args):
    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Camera unavailable: open DroidCam Client first')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    state, history = State(), deque(maxlen=30)
    group, pair_index = '11KP', 1
    print('1/2/3: 3/5/11KP | N: next pair | R: reset | Q: exit')
    try:
        while True:
            t = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                print('Camera read failed'); break
            h, w = frame.shape[:2]
            p = process(model, frame, state, args.device)
            ready = p['status'][group] == 'READY'
            color = (0, 255, 0) if ready else (0, 180, 255)
            for box in p['boxes']:
                if np.isfinite(box).all():
                    x1,y1,x2,y2 = map(int, box)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            i,j = PAIRS[group][pair_index % len(PAIRS[group])]
            rows = ['DEER-CV | Geometry', f'Mode: {group} | EMA: {ALPHA}',
                    f'FPS: {1/np.mean(history):.1f}' if history else 'FPS: --',
                    f'Inference: {p["inference_ms"]:.2f} ms',
                    f'Heads: {len(p["boxes"])}']
            rows += [f'{g}: {p["status"][g]} {state.streak[g]}/{WARMUP}' for g in GROUPS]
            if ready:
                xy = p['ema'][:GROUPS[group], :2]
                d, ratios = geometry(xy, group)
                a,b = tuple(np.rint(xy[0]).astype(int)), tuple(np.rint(xy[1]).astype(int))
                cv2.line(frame, a, b, (255, 180, 0), 2)
                a,b = tuple(np.rint(xy[i]).astype(int)), tuple(np.rint(xy[j]).astype(int))
                cv2.line(frame, a, b, (0, 255, 0), 2)
                for k, pt in enumerate(xy):
                    x,y = np.rint(pt).astype(int)
                    cv2.circle(frame, (x,y), 4, (0,255,0), -1)
                    cv2.putText(frame, f'K{k}', (x+5,max(12,y-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,0), 1)
                rows += ['', f'D01: {d["D_0_1_px"]:.3f} px',
                         f'D{i}-{j}: {d[f"D_{i}_{j}_px"]:.3f} px',
                         f'R{i}-{j}: {ratios.get(f"R_{i}_{j}", 1.):.5f}',
                         f'Distances: {len(d)} | Ratios: {len(ratios)}', 'Quality: READY']
            else:
                rows += ['', 'NO MEASUREMENT', *(p['raw_reasons'][group] or p['ema_reasons'][group] or ['WARMUP'])]
            rows += ['', '1/2/3: mode | N: next pair', 'R: reset | Q: exit']
            height = max(h, len(rows)*23+20, 480)
            canvas = cv2.copyMakeBorder(frame,0,height-h,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
            panel = np.full((height,390,3),25,np.uint8)
            for k,line in enumerate(rows):
                cv2.putText(panel,line,(12,23+k*23),cv2.FONT_HERSHEY_SIMPLEX,.49,(235,235,235),1,cv2.LINE_AA)
            display = np.hstack((canvas,panel))
            s = min(1., 1280/display.shape[1], 800/display.shape[0])
            if s < 1:
                display = cv2.resize(display,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
            cv2.imshow('DEER-CV Geometry | DroidCam',display)
            key = cv2.waitKey(1)&255
            if key in (ord('q'),ord('Q'),27): break
            if key in (ord('1'),ord('2'),ord('3')):
                group = list(GROUPS)[key-ord('1')]; pair_index=1
            elif key in (ord('n'),ord('N')): pair_index += 1
            elif key in (ord('r'),ord('R')): state.reset()
            history.append(time.perf_counter()-t)
    finally:
        cap.release(); cv2.destroyAllWindows()


META = ['deer_id','session_id','source_video','frame_id','timestamp_s','source_fps',
        'width','height','detection_conf','image_path','group','reference_px']
DIST = [f'D_{i}_{j}_px' for i,j in PAIRS['11KP']]
RATIO = [f'R_{i}_{j}' for i,j in PAIRS['11KP'] if (i,j)!=(0,1)]
COORD = [f'K{k}_{c}' for k in range(11) for c in ('raw_x','raw_y','confidence','ema_x','ema_y')]
LOG = ['deer_id','session_id','source_video','frame_id','timestamp_s','heads','inference_ms'] + [f'{g}_{s}' for g in GROUPS for s in ('status','raw_reasons','ema_reasons')]
SUM = ['deer_id','session_id','source_video','group','decoded_frames','ready_frames','ready_pct','saved_samples','reported_fps','duration_est_s','status']


def offline(cv2, model, args):
    dataset = args.dataset.resolve()
    if not dataset.is_dir(): raise SystemExit(f'Dataset folder not found: {dataset}')
    videos = sorted(p for p in dataset.glob('*/*') if p.is_file() and p.suffix.lower() in ('.mp4','.mov','.avi','.mkv','.m4v'))
    if not videos: raise SystemExit('No videos. Expected DATASET/RUSA_001/SESSION_01.mp4')
    ids = [(p.parent.name.casefold(),p.stem.casefold()) for p in videos]
    if len(set(ids)) != len(ids): raise SystemExit('Duplicate session names within a deer folder')
    out = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:',out,flush=True)
    with (out/'features.csv').open('w',newline='',encoding='utf-8') as ff, \
         (out/'frame_log.csv').open('w',newline='',encoding='utf-8') as lf, \
         (out/'session_summary.csv').open('w',newline='',encoding='utf-8') as sf:
        fw,lw,sw = csv.DictWriter(ff,META+DIST+RATIO+COORD),csv.DictWriter(lf,LOG),csv.DictWriter(sf,SUM)
        for writer in (fw,lw,sw): writer.writeheader()
        for video in videos:
            deer,session = video.parent.name,video.stem
            source = str(video.relative_to(dataset))
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or fps<=0:
                cap.release()
                print('SKIP (cannot open or invalid FPS):',source,flush=True)
                for g in GROUPS:
                    sw.writerow(dict(deer_id=deer,session_id=session,source_video=source,group=g,status='OPEN_OR_FPS_ERROR'))
                continue
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            state, ready_counts, saved_counts = State(),Counter(),Counter()
            index, current_bin, candidate = 0, None, None
            print(f'Processing {source} | reported FPS {fps:.3f}',flush=True)

            def flush_candidate(c):
                if c is None: return
                fid,ts,frame,p = c
                rel = ''
                if args.save_frames:
                    path = out/'frames'/deer/session/f'frame_{fid:08d}.jpg'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if not cv2.imwrite(str(path),frame,[cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise RuntimeError(f'Could not save {path}')
                    rel = str(path.relative_to(out))
                h,w=frame.shape[:2]
                for g,n in GROUPS.items():
                    if p['status'][g]!='READY': continue
                    d,r=geometry(p['ema'][:n,:2],g)
                    row=dict(deer_id=deer,session_id=session,source_video=source,frame_id=fid,timestamp_s=ts,
                             source_fps=fps,width=w,height=h,detection_conf=float(p['scores'][0]),image_path=rel,group=g,reference_px=d['D_0_1_px'])
                    row.update(d);row.update(r)
                    for k in range(n):
                        for name,val in zip(('raw_x','raw_y','confidence','ema_x','ema_y'),(*p['raw'][k],*p['ema'][k,:2])):
                            row[f'K{k}_{name}']=float(val)
                    fw.writerow(row);saved_counts[g]+=1

            try:
                while True:
                    ok,frame=cap.read()
                    if not ok or frame is None: break
                    ts=index/fps
                    bin_id=math.floor(ts/args.interval)
                    if bin_id!=current_bin:
                        flush_candidate(candidate);candidate=None;current_bin=bin_id
                    p=process(model,frame,state,args.device)
                    row=dict(deer_id=deer,session_id=session,source_video=source,frame_id=index,timestamp_s=ts,heads=len(p['boxes']),inference_ms=p['inference_ms'])
                    for g in GROUPS:
                        row[f'{g}_status']=p['status'][g]
                        row[f'{g}_raw_reasons']=';'.join(p['raw_reasons'][g])
                        row[f'{g}_ema_reasons']=';'.join(p['ema_reasons'][g])
                        ready_counts[g]+=int(p['status'][g]=='READY')
                    lw.writerow(row)
                    count=sum(v=='READY' for v in p['status'].values())
                    # Same selected source frame for every READY group in this time bin.
                    # Prefer more complete groups; ties use earliest eligible frame.
                    if count and (candidate is None or count>sum(v=='READY' for v in candidate[3]['status'].values())):
                        candidate=(index,ts,frame.copy(),p)
                    index+=1
                    if index%300==0: print('  decoded frames:',index,flush=True)
                flush_candidate(candidate)
            finally:
                cap.release()
            status='DECODED' if index and (expected<=0 or index>=expected) else 'CHECK_DECODE_COUNT'
            for g in GROUPS:
                sw.writerow(dict(deer_id=deer,session_id=session,source_video=source,group=g,decoded_frames=index,
                                 ready_frames=ready_counts[g],ready_pct=100*ready_counts[g]/max(index,1),saved_samples=saved_counts[g],
                                 reported_fps=fps,duration_est_s=index/fps,status=status))
            ff.flush();lf.flush();sf.flush()
            print('  decoded:',index,'| saved:',dict(saved_counts),'|',status,flush=True)
    print('=== EXTRACTION FINISHED ===',out,flush=True)


def self_test():
    xy=np.array([[220,180],[300,180],[260,240],[200,150],[320,150],[160,100],[360,100],
                 [240,270],[280,270],[260,260],[260,285]],float)
    raw=np.column_stack((xy,np.full(11,.95)))
    box=np.array([140,80,380,310],float)
    for g,n in GROUPS.items():
        d,r=geometry(xy,g); _,r2=geometry(xy*2+33,g)
        assert len(d)==n*(n-1)//2 and len(r)==len(d)-1
        assert np.allclose(list(r.values()),list(r2.values()))
        theta=.4;rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        _,r3=geometry(xy@rot.T,g);assert np.allclose(list(r.values()),list(r3.values()))
    state=State()
    for t in range(WARMUP):
        _,status,_,_=state.update(raw,box,.95,640,480)
        assert status['11KP']==('READY' if t==WARMUP-1 else 'WARMUP')
    missing=raw.copy();missing[7,2]=.1
    _,status,_,_=state.update(missing,box,.95,640,480)
    assert status=={'3KP':'READY','5KP':'READY','11KP':'WAIT'}
    assert np.isnan(state.xy[7]).all()
    state.reset();assert np.isnan(state.xy).all() and not any(state.streak.values())
    assert 'HEAD AT EDGE' in gate(raw,np.array([0,80,380,310]),.95,640,480)['3KP']
    print('SELF TEST PASS: distance counts, ratio scale/rotation invariance, warmup, group rejection, reset, edge gate')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--live',action='store_true')
    mode.add_argument('--dataset',type=Path)
    mode.add_argument('--self-test',action='store_true')
    parser.add_argument('--camera',type=int,default=1)
    parser.add_argument('--device',default='xpu')
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--output',type=Path,default=ROOT/'testing/geometry_dataset')
    parser.add_argument('--interval',type=float,default=1.)
    parser.add_argument('--save-frames',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test();return
    if not math.isfinite(args.interval) or args.interval<=0: parser.error('--interval must be positive and finite')
    if not args.model.exists(): raise SystemExit(f'Model not found: {args.model}')
    import cv2
    from ultralytics import YOLO
    model=YOLO(str(args.model),task='pose')
    if args.live: live(cv2,model,args)
    else: offline(cv2,model,args)


if __name__=='__main__': main()
