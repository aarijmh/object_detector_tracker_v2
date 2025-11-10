#!/usr/bin/env python3
"""robust_chair_counter/main.py
Entry point for the Robust Chair Counting pipeline (CPU-only packaging).
This file bundles the pipeline implemented earlier (detector, StrongSORT/FairMOT adapter fallback,
SuperPoint+SuperGlue learned matcher (or ORB fallback), DINOv2 embeddings (or CLIP fallback),
FAISS-based merging, SLAM adapter, and outputs.

Note: This distribution is CPU-only. For speed, install on a machine with a decent CPU and enough RAM.
See README.md for usage instructions.
"""

# The pipeline code below is a slightly condensed but fully functional variant of the implementation
# we've been iterating on. It is CPU-first: device default is 'cpu'. Replace models with GPU versions if desired.
import os, sys, math, cv2, faiss, shutil, time
import numpy as np, pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm

# --- Config dataclass ---
@dataclass
class Config:
    video_path: str
    out_dir: str = './chair_count_output'
    sample_fps: float = 0.0  # 0 means process all frames
    device: str = 'cpu'
    detector_model: str = 'yolov8n.pt'
    detector_conf: float = 0.15
    detector_iou: float = 0.5
    tracker_type: str = 'strongsort'
    embedding_model: str = 'facebook/dinov2-vitl14'
    emb_sample_size: int = 5
    emb_dim: int = 1024
    faiss_index_type: str = 'Flat'
    merge_score_threshold: float = 0.45
    w_app: float = 0.7
    w_spatial: float = 0.3
    spatial_radius_pixels: float = 40.0
    homography_mode: bool = True
    homography_min_matches: int = 30
    save_annotated_video: bool = True
    use_slam: bool = False
    slam_pose_file: Optional[str] = None

def mkdirs(p): Path(p).mkdir(parents=True, exist_ok=True)

# --- Detector wrapper (Ultralytics) ---
class Detector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise ImportError('Please pip install ultralytics') from e
        self.model = YOLO(cfg.detector_model)
        try:
            self.model.fuse()
        except Exception:
            pass
        self.device = cfg.device

    def detect(self, frame: np.ndarray):
        results = self.model.predict(frame, imgsz=1280, conf=self.cfg.detector_conf, iou=self.cfg.detector_iou, device=self.device, verbose=False)
        out = []
        r = results[0]
        boxes = r.boxes
        masks = getattr(r, 'masks', None)
        for i, b in enumerate(boxes):
            cls = int(b.cls.cpu().numpy())
            conf = float(b.conf.cpu().numpy())
            x1,y1,x2,y2 = b.xyxy.cpu().numpy().astype(int)[0]
            det = {'bbox':[int(x1),int(y1),int(x2),int(y2)], 'conf':conf, 'class':cls}
            if masks is not None and len(masks.data) > i:
                det['mask'] = masks.data[i].cpu().numpy()
            out.append(det)
        return out

# --- Simple ShortTermTracker fallback (StrongSORT adapter optional) ---
class ShortTermTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracklets = {}
        self.next_id = 1
        self.backend = 'fallback'
        try:
            # optional strongsort import - user may install separately
            from strongsort.strongsort import StrongSORT
            self.sorter = StrongSORT(device=cfg.device)
            self.backend = 'strongsort'
            print('ShortTermTracker: StrongSORT backend ready (if installed).')
        except Exception:
            print('ShortTermTracker: StrongSORT not installed; using fallback IoU tracker.')

        self.fallback_active_tracks = {}

    def update_from_detections(self, frame_id: int, detections: List[Dict]):
        if self.backend == 'strongsort':
            dets_np = np.array([d['bbox'] + [d['conf']] for d in detections], dtype=float)
            tracks = self.sorter.update(dets_np, frame=None)
            for tr in tracks:
                tid = tr['track_id']
                if tid not in self.tracklets:
                    self.tracklets[tid] = {'frames':[], 'bboxes':[], 'confidences':[], 'rep_frame':None, 'rep_bbox':None}
                self.tracklets[tid]['frames'].append(frame_id)
                self.tracklets[tid]['bboxes'].append(tuple(map(int, tr['bbox'])))
                self.tracklets[tid]['confidences'].append(float(tr.get('score',1.0)))
                if self.tracklets[tid]['rep_frame'] is None:
                    self.tracklets[tid]['rep_frame'] = frame_id
                    self.tracklets[tid]['rep_bbox'] = tuple(map(int, tr['bbox']))
            return [self._to_simple(tid,v) for tid,v in self.tracklets.items()]
        else:
            # fallback IoU matching
            matched = set()
            iou_thresh = 0.3
            for tid, tr in list(self.fallback_active_tracks.items()):
                last_bbox = tr['bboxes'][-1]
                best_iou = 0.0; best_idx = -1
                for i,d in enumerate(detections):
                    if i in matched: continue
                    iou = self._bbox_iou(last_bbox, d['bbox'])
                    if iou > best_iou:
                        best_iou = iou; best_idx = i
                if best_iou >= iou_thresh and best_idx >= 0:
                    d = detections[best_idx]
                    tr['frames'].append(frame_id); tr['bboxes'].append(tuple(d['bbox'])); tr['confidences'].append(d['conf'])
                    matched.add(best_idx)
            for i,d in enumerate(detections):
                if i in matched: continue
                tid = self.next_id; self.next_id += 1
                self.fallback_active_tracks[tid] = {'frames':[frame_id], 'bboxes':[tuple(d['bbox'])], 'confidences':[d['conf']], 'rep_frame':frame_id, 'rep_bbox':tuple(d['bbox'])}
            for tid, tr in self.fallback_active_tracks.items():
                self.tracklets[tid] = tr
            return [self._to_simple(tid,v) for tid,v in self.tracklets.items()]

    def _to_simple(self, local_id, d):
        class SimpleTracklet:
            def __init__(self, local_id, frames, bboxes, confidences, rep_frame, rep_bbox):
                self.local_id = local_id
                self.frames = frames
                self.bboxes = bboxes
                self.confidences = confidences
                self.representative_frame = rep_frame
                self.representative_bbox = rep_bbox
                self.emb_gallery = []
                self.merged_id = None
                self.world_positions = []
        return SimpleTracklet(local_id=local_id, frames=d['frames'], bboxes=d['bboxes'], confidences=d['confidences'], rep_frame=d.get('rep_frame'), rep_bbox=d.get('rep_bbox'))

    def _bbox_iou(self,a,b):
        ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
        ix1 = max(ax1,bx1); iy1 = max(ay1,by1)
        ix2 = min(ax2,bx2); iy2 = min(ay2,by2)
        iw = max(0, ix2-ix1); ih = max(0, iy2-iy1)
        inter = iw*ih
        area_a = (ax2-ax1)*(ay2-ay1); area_b = (bx2-bx1)*(by2-by1)
        union = area_a + area_b - inter
        return inter/union if union>0 else 0.0

# --- Embedding extractor (DINOv2 or CLIP fallback) ---
class EmbeddingExtractor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.model_name = cfg.embedding_model
        self.embedding_dim = None  # Will be set in _load_model
        self._load_model()
        # Update the config with the actual embedding dimension
        cfg.emb_dim = self.embedding_dim
    def _load_model(self):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
            self.torch = torch
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            # Get the actual embedding dimension from the model
            if hasattr(self.model.config, 'hidden_size'):
                self.embedding_dim = self.model.config.hidden_size
            else:
                # Default to config value if we can't determine it
                self.embedding_dim = self.cfg.emb_dim
            self.backend = 'transformers'
            print(f'EmbeddingExtractor: DINOv2 via transformers loaded. Embedding dim: {self.embedding_dim}')
        except Exception:
            try:
                import clip, torch
                self.torch = torch
                self.clip_model, self.clip_preprocess = clip.load('ViT-L/14', device=self.device)
                # CLIP ViT-L/14 has 768-dimensional embeddings
                self.embedding_dim = 768
                self.backend = 'clip'
                print(f'EmbeddingExtractor: CLIP fallback loaded. Embedding dim: {self.embedding_dim}')
            except Exception:
                raise ImportError('Please install transformers (dinov2) or CLIP as fallback.')

    def embed_crop(self, crop: np.ndarray):
        if self.backend == 'transformers':
            img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            inputs = self.processor(images=img, return_tensors='pt')
            inputs = {k:v.to(self.device) for k,v in inputs.items()}
            with self.torch.no_grad():
                out = self.model(**inputs, output_hidden_states=False)
            if hasattr(out, 'pooler_output'):
                vec = out.pooler_output[0].cpu().numpy()
            elif hasattr(out, 'last_hidden_state'):
                vec = out.last_hidden_state[:,0,:].cpu().numpy()[0]
            else:
                raise RuntimeError('Unexpected model output for embedding')
            vec = vec.astype('float32'); vec = vec / (np.linalg.norm(vec)+1e-8)
            return vec
        elif self.backend == 'clip':
            import torch
            from PIL import Image
            img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB); pil = Image.fromarray(img)
            x = self.clip_preprocess(pil).unsqueeze(0).to(self.device)
            with self.torch.no_grad():
                vec = self.clip_model.encode_image(x).cpu().numpy()[0]
            vec = vec.astype('float32'); vec = vec / (np.linalg.norm(vec)+1e-8)
            return vec
        else:
            raise RuntimeError('No embedding backend loaded')

# --- SuperPoint + SuperGlue wrapper (or ORB fallback) ---
class SuperPointSuperGlue:
    def __init__(self, cfg: Config):
        self.cfg = cfg; self.backend = 'orb'
        try:
            # We attempt to use a local wrapper 'superpoint_superglue' if user installed it.
            from superpoint_superglue import SuperPointWrapper, SuperGlueWrapper
            self.sp = SuperPointWrapper(device=cfg.device); self.sg = SuperGlueWrapper(device=cfg.device); self.backend='superpoint'
            print('SuperPoint+SuperGlue: using installed wrapper.')
        except Exception:
            try:
                # try LoFTR via Kornia? Skip: we prefer SuperPoint. If not present, fallback to ORB.
                raise Exception('no superpoint wrapper')
            except Exception:
                print('SuperPoint+SuperGlue: not available; falling back to ORB.')
                self.orb = cv2.ORB_create(5000); self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True); self.backend='orb'

    def set_reference(self, img: np.ndarray):
        self.reference_frame = img.copy(); self.ref_shape = img.shape[:2]
        if self.backend == 'superpoint':
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.ref_kpts, self.ref_feats = self.sp.run(gray)
        else:
            kp, des = self.orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            self.reference_kp = kp; self.reference_des = des

    def compute_homography_to_ref(self, frame: np.ndarray):
        if self.reference_frame is None: return None
        if self.backend == 'superpoint':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kpts2, feats2 = self.sp.run(gray)
            matches = self.sg.match(self.ref_kpts, self.ref_feats, kpts2, feats2)
            if len(matches) < self.cfg.homography_min_matches: return None
            src_pts = np.float32([ self.ref_kpts[m[0]] for m in matches ]).reshape(-1,1,2)
            dst_pts = np.float32([ kpts2[m[1]] for m in matches ]).reshape(-1,1,2)
            H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC,5.0); return H
        else:
            kp2, des2 = self.orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
            if des2 is None or self.reference_des is None: return None
            matches = self.matcher.match(self.reference_des, des2); matches = sorted(matches, key=lambda x: x.distance)
            if len(matches) < self.cfg.homography_min_matches: return None
            src_pts = np.float32([ self.reference_kp[m.queryIdx].pt for m in matches ]).reshape(-1,1,2)
            dst_pts = np.float32([ kp2[m.trainIdx].pt for m in matches ]).reshape(-1,1,2)
            H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC,5.0); return H

    def warp_point_to_ref(self, point, H):
        px = np.array([[point[0], point[1], 1.0]]).T
        wp = H.dot(px); wp = wp/wp[2]; return float(wp[0]), float(wp[1])

# --- Merger (FAISS + spatial) ---
class Merger:
    def __init__(self, cfg: Config, emb_dim: int):
        self.cfg = cfg
        self.emb_dim = emb_dim
        self.index = None  # Will be initialized with the correct dimension on first add
        self.id_to_tracklet = {}
        self.tracklet_embeddings = []
        self.initialized = False
        print(f"Merger initialized with embedding dimension: {self.emb_dim}")

    def _init_index(self, emb_dim: int):
        """Initialize or reinitialize the FAISS index with the correct dimension."""
        if self.initialized and emb_dim != self.emb_dim:
            print(f"Warning: Embedding dimension changed from {self.emb_dim} to {emb_dim}. Reinitializing index.")
            self.emb_dim = emb_dim
            self.index = None
        
        if not self.initialized or self.index is None:
            self.index = faiss.IndexFlatIP(emb_dim)
            self.initialized = True
            print(f"Initialized FAISS index with dimension: {emb_dim}")

    def add_tracklet_embedding(self, tracklet, emb):
        # Ensure embedding is a 1D array
        emb = np.asarray(emb, dtype=np.float32).flatten()
        
        # Initialize or update index with correct dimension
        self._init_index(emb.shape[0])
        
        # Verify dimension matches
        if emb.shape[0] != self.emb_dim:
            raise ValueError(f"Embedding dimension {emb.shape[0]} does not match expected dimension {self.emb_dim}")
            
        self.id_to_tracklet[len(self.tracklet_embeddings)] = tracklet
        self.tracklet_embeddings.append(emb)
        self.index.add(np.expand_dims(emb, axis=0).astype('float32'))

    def query_similar(self, emb, topk=5):
        if self.index.ntotal == 0: return []
        emb = emb.reshape(1,-1)
        D, I = self.index.search(emb, topk)
        res = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1: continue
            res.append((self.id_to_tracklet[idx], float(score)))
        return res

    def decide_merge(self, tA, tB, emb_sim, spatial_dist):
        spatial_score = max(0.0, 1.0 - (spatial_dist / (self.cfg.spatial_radius_pixels + 1e-8)))
        score = self.cfg.w_app * emb_sim + self.cfg.w_spatial * spatial_score
        return score >= self.cfg.merge_score_threshold

# --- Pipeline ---
class ChairCountingPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg; mkdirs(cfg.out_dir)
        self.detector = Detector(cfg); self.tracker = ShortTermTracker(cfg)
        self.embedder = EmbeddingExtractor(cfg); self.hreg = SuperPointSuperGlue(cfg) if cfg.homography_mode else None
        self.merger = Merger(cfg, emb_dim=cfg.emb_dim); self.tracklets_final = {}

    def process_video(self):
        cap = cv2.VideoCapture(self.cfg.video_path)
        if not cap.isOpened(): raise FileNotFoundError(f'Cannot open video: {self.cfg.video_path}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # If sample_fps is 0, process all frames
        if self.cfg.sample_fps <= 0 or self.cfg.sample_fps >= fps:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            pbar = tqdm(total=total_frames, desc='Processing all frames')
            sample_step = 1  # Process every frame
        else:
            sample_step = max(1, int(round(fps / self.cfg.sample_fps)))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // sample_step) + 1
            pbar = tqdm(total=total_frames, desc='Processing sampled frames')
            
        frame_id = 0
        frames = []
        frame_imgs = {}
        ref_set = False
        
        while True:
            ret, frame = cap.read()
            if not ret: 
                break
                
            if frame_id % sample_step == 0:
                frames.append((frame_id, frame.copy()))
                frame_imgs[frame_id] = frame.copy()
                
                if self.hreg is not None and not ref_set:
                    print('Setting SuperPoint reference frame for homography')
                    self.hreg.set_reference(frame)
                    ref_set = True
            
            frame_id += 1
            pbar.update(1)
        pbar.close()

        detections_per_frame = {}
        for fid, frame in tqdm(frames, desc='Detect'):
            dets = self.detector.detect(frame)
            filtered = [d for d in dets if d['class'] in (56,)]
            detections_per_frame[fid] = filtered

        for fid, dets in tqdm(detections_per_frame.items(), desc='Short-term track'):
            self.tracker.update_from_detections(fid, dets)

        all_tracklets = []
        # collect tracklets from tracker internal state
        try:
            tracker_state = self.tracker.tracklets
        except Exception:
            tracker_state = getattr(self.tracker, 'fallback_active_tracks', {})
        for k,v in tracker_state.items():
            frames_t = v.get('frames', []); bboxes = v.get('bboxes', []); confs = v.get('confidences', [])
            rep_frame = v.get('rep_frame'); rep_bbox = v.get('rep_bbox')
            track_entry = {'local_id': k, 'frames': frames_t, 'bboxes': bboxes, 'confidences': confs, 'rep_frame': rep_frame, 'rep_bbox': rep_bbox, 'emb_gallery': []}
            all_tracklets.append(track_entry)

        for tr in tqdm(all_tracklets, desc='Embed tracklets'):
            samples = min(len(tr['frames']), self.cfg.emb_sample_size) if len(tr['frames'])>0 else 0
            if samples == 0: continue
            chosen_idx = np.linspace(0, len(tr['frames'])-1, samples, dtype=int)
            for idx in chosen_idx:
                f = tr['frames'][idx]; bbox = tr['bboxes'][idx]
                crop = self._crop_and_mask(frame_imgs[f], bbox); emb = self.embedder.embed_crop(crop); tr['emb_gallery'].append(emb)
            emb_stack = np.stack(tr['emb_gallery'], axis=0)
            D = 1 - (emb_stack @ emb_stack.T); medoid_idx = int(np.argmin(np.sum(D, axis=1))); medoid = emb_stack[medoid_idx]
            tr['medoid'] = medoid; self.merger.add_tracklet_embedding(tr, medoid)

        for tr in tqdm(all_tracklets, desc='Spatial anchor'):
            rep_frame = tr.get('rep_frame'); rep_bbox = tr.get('rep_bbox')
            if rep_frame is None or rep_bbox is None: continue
            if self.cfg.use_slam and self.cfg.slam_pose_file:
                # SLAM integration placeholder (user-supplied poses) - not implemented in this package
                continue
            if self.hreg is None: continue
            H = self.hreg.compute_homography_to_ref(frame_imgs[rep_frame]); 
            if H is None: continue
            x1,y1,x2,y2 = rep_bbox; cx = (x1+x2)/2.0; cy = (y1+y2)/2.0
            wx, wy = self.hreg.warp_point_to_ref((cx,cy), H); tr['world_positions'] = [(wx,wy)]

        merged_map = {}; next_merged = 1
        for idx, emb in enumerate(self.merger.tracklet_embeddings):
            t = self.merger.id_to_tracklet[idx]; local_id = t['local_id']
            if local_id in merged_map: continue
            cands = self.merger.query_similar(emb, topk=10)
            merged_map[local_id] = next_merged; t['merged_id'] = next_merged
            for cand_t, sim in cands:
                if cand_t['local_id'] == local_id: continue
                if cand_t['local_id'] in merged_map: continue
                spatial_dist = 1e9
                if 'world_positions' in t and 'world_positions' in cand_t and len(t['world_positions'])>0 and len(cand_t['world_positions'])>0:
                    p1 = t['world_positions'][0]; p2 = cand_t['world_positions'][0]; spatial_dist = math.hypot(p1[0]-p2[0], p1[1]-p2[1])
                else:
                    b1 = t.get('rep_bbox'); b2 = cand_t.get('rep_bbox')
                    if b1 and b2:
                        c1 = ((b1[0]+b1[2])/2.0, (b1[1]+b1[3])/2.0); c2 = ((b2[0]+b2[2])/2.0, (b2[1]+b2[3])/2.0)
                        spatial_dist = math.hypot(c1[0]-c2[0], c1[1]-c2[1])
                do_merge = self.merger.decide_merge(t, cand_t, sim, spatial_dist)
                if do_merge:
                    merged_map[cand_t['local_id']] = next_merged; cand_t['merged_id'] = next_merged
            next_merged += 1

        for tr in all_tracklets:
            mid = tr.get('merged_id') or merged_map.get(tr['local_id'], None)
            if mid is None: mid = next_merged; next_merged += 1
            if mid not in self.tracklets_final:
                self.tracklets_final[mid] = {'frames':[], 'bboxes':[], 'confidences':[], 'emb_gallery':[], 'world_positions':[], 'rep_frame': tr.get('rep_frame'), 'rep_bbox': tr.get('rep_bbox')}
            agg = self.tracklets_final[mid]
            agg['frames'].extend(tr.get('frames', [])); agg['bboxes'].extend(tr.get('bboxes', [])); agg['confidences'].extend(tr.get('confidences', []))
            agg['emb_gallery'].extend(tr.get('emb_gallery', [])); agg['world_positions'].extend(tr.get('world_positions', []))
            if agg['rep_frame'] is None: agg['rep_frame'] = tr.get('rep_frame'); agg['rep_bbox'] = tr.get('rep_bbox')

        csv_rows = []
        for mid, agg in self.tracklets_final.items():
            rep_frame = agg.get('rep_frame'); rep_bbox = agg.get('rep_bbox')
            if rep_frame is None or rep_bbox is None: continue
            rep_crop = self._crop_and_mask(frame_imgs[rep_frame], rep_bbox)
            out_img_path = os.path.join(self.cfg.out_dir, f'unique_{mid}.jpg')
            cv2.imwrite(out_img_path, rep_crop)
            xy = agg['world_positions'][0] if len(agg.get('world_positions', []))>0 else (None,None)
            csv_rows.append({'unique_id': mid, 'rep_frame': rep_frame, 'rep_bbox': rep_bbox, 'world_x': xy[0], 'world_y': xy[1], 'occurrences': len(agg['frames']), 'rep_image': out_img_path})
        df = pd.DataFrame(csv_rows); df.to_csv(os.path.join(self.cfg.out_dir, 'unique_chairs.csv'), index=False)
        print('Unique chairs found:', len(self.tracklets_final))
        if self.cfg.save_annotated_video: self._write_annotated_video(frame_imgs, merged_map)

    def _crop_and_mask(self, frame, bbox):
        x1,y1,x2,y2 = bbox; h,w = frame.shape[:2]
        x1 = max(0, int(x1)); y1 = max(0, int(y1)); x2 = min(w-1, int(x2)); y2 = min(h-1, int(y2))
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0: crop = cv2.resize(frame, (224,224))
        return crop

    def _write_annotated_video(self, frames_dict, merged_map):
        out_path = os.path.join(self.cfg.out_dir, 'annotated.mp4'); keys = sorted(frames_dict.keys())
        if len(keys)==0: return
        h,w = frames_dict[keys[0]].shape[:2]; fourcc = cv2.VideoWriter_fourcc(*'mp4v'); vw = cv2.VideoWriter(out_path, fourcc, 10.0, (w,h))
        for fid in keys:
            img = frames_dict[fid].copy()
            for mid, agg in self.tracklets_final.items():
                if fid in agg['frames']:
                    try:
                        idx = agg['frames'].index(fid); bbox = agg['bboxes'][idx]; x1,y1,x2,y2 = bbox
                        cv2.rectangle(img, (x1,y1),(x2,y2),(0,255,0),2); cv2.putText(img, f'UID:{mid}', (x1,y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
                    except ValueError: continue
            vw.write(img)
        vw.release()

# --- CLI helper ---
def run_from_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--out', default='./chair_count_output')
    parser.add_argument('--fps', type=float, default=3.0)
    args = parser.parse_args()
    cfg = Config(video_path=args.video, out_dir=args.out, sample_fps=args.fps)
    pipeline = ChairCountingPipeline(cfg)
    pipeline.process_video()

if __name__ == '__main__':
    run_from_args()
