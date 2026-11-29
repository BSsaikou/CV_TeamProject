"""고전 기법 · U-Net · DeepLabV3+ 정성 비교 그림과 처리 시간 측정.

같은 테스트 슬라이스에 대해 세 방법의 예측을 한 줄로 나란히 저장하고,
슬라이스별 Dice로 성공·실패 사례를 자동으로 고른다.
딥러닝 두 모델의 이미지당 처리 시간(GPU·CPU)과 파라미터 수도 함께 측정한다.

실행 예 (실험 2: 전체 슬라이스)
    python compare.py --data ./kaggle_3m \
        --unet results_unet_batchdice_lr1e-4/best.pt \
        --deeplab results_deeplabv3plus/best.pt \
        --out results_compare_exp2

실행 예 (실험 1: 종양 슬라이스만)
    python compare.py --data ./kaggle_3m --tumor-only \
        --unet results_unet_tumor_only/best.pt \
        --deeplab results_deeplabv3plus_tumor_only/best.pt \
        --out results_compare_exp1

결과
    <out>/summary.json   세 방법의 Global Dice/IoU, 처리 시간(ms), 파라미터 수
    <out>/per_slice.csv  슬라이스별 Dice (세 방법)
    <out>/figures/       success_*, failure_*, contrast_*, (실험 2만) empty_fp_* 그림
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from baseline_v2 import segment
from dataset import LGGDataset
from deeplabv3plus import DeepLabV3Plus
from preprocess import read_flair
from unet import UNet

# =====================================================================
# 설정값
# =====================================================================
CLASSICAL_PARAMS_DEFAULT = Path('고전기법(baseline) 결과/results_flair/best_params.json')
CLASSICAL_PARAMS_TUMOR_ONLY = Path('고전기법(baseline) 결과/results_flair_tumor_only/best_params.json')
METHODS = ('classical', 'unet', 'deeplabv3plus')
TITLES = ('Input FLAIR', 'Ground truth', 'Classical', 'U-Net', 'DeepLabV3+')
MIN_TUMOR_PX = 100          # 실패 사례 선택 시 너무 작은 종양(몇 픽셀)은 제외


# =====================================================================
# 지표 계산
# =====================================================================
def slice_dice(pred, gt):
    """슬라이스 한 장의 Dice (예측·정답 모두 비면 1)."""
    inter = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    return 1.0 if total == 0 else 2.0 * inter / total


class GlobalCounter:
    """train.py·baseline_v2.py와 같은 Global Dice/IoU (픽셀 합산)."""

    def __init__(self):
        self.inter = self.pred = self.gt = 0

    def add(self, pred, gt):
        self.inter += int(np.logical_and(pred, gt).sum())
        self.pred += int(pred.sum())
        self.gt += int(gt.sum())

    def result(self):
        total = self.pred + self.gt
        dice = 2 * self.inter / total if total else 1.0
        iou = self.inter / (total - self.inter) if total else 1.0
        return dice, iou


# =====================================================================
# 모델 불러오기 · 처리 시간 측정
# =====================================================================
def load_model(model_class, checkpoint, device):
    model = model_class().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.eval()


@torch.no_grad()
def time_model(model, images, device, warmup=10, limit=None):
    """이미지 1장씩 넣었을 때의 평균 처리 시간(ms). 파일 읽기는 제외."""
    images = images[:limit] if limit else images
    for image in images[:warmup]:                       # 준비 운동 (첫 실행 지연 제외)
        model(image[None].to(device))
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for image in images:
        model(image[None].to(device))
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / len(images)


# =====================================================================
# 비교 그림
# =====================================================================
def overlay(gray_bgr, pred, gt):
    """초록=일치, 빨강=과검출, 파랑=미검출 (train.py와 같은 색)."""
    out = gray_bgr.copy()
    out[pred & gt] = (0, 255, 0)
    out[pred & ~gt] = (0, 0, 255)
    out[~pred & gt] = (255, 0, 0)
    return out


def save_panel(path, image, gt, preds, dices, item):
    """[입력 | 정답 | 고전 | U-Net | DeepLabV3+] 한 줄 그림 저장."""
    gray = np.rint(image * 255).clip(0, 255).astype(np.uint8)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tiles = [gray_bgr, cv2.cvtColor(gt.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)]
    tiles += [overlay(gray_bgr, preds[m], gt) for m in METHODS]
    panel = np.hstack(tiles)

    # ----- 제목 줄 (방법 이름 + Dice) -----
    w = gray.shape[1]
    header = np.full((44, panel.shape[1], 3), 25, dtype=np.uint8)
    labels = list(TITLES[:2]) + [f'{t}  Dice {dices[m]:.2f}' for t, m in zip(TITLES[2:], METHODS)]
    for col, text in enumerate(labels):
        cv2.putText(header, text, (col * w + 8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    name = f"{item['patient']} #{Path(item['image']).stem.rsplit('_', 1)[-1]}  ({int(gt.sum())} px)"
    cv2.putText(header, name, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1,
                cv2.LINE_AA)

    ok, encoded = cv2.imencode('.png', np.vstack((header, panel)))
    if not ok:
        raise ValueError(f'그림 저장 실패: {path}')
    encoded.tofile(str(path))                           # 한글 경로 대응


# =====================================================================
# 메인
# =====================================================================
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=None, help='kaggle_3m 경로')
    parser.add_argument('--split', type=Path, default=Path('splits/split.json'))
    parser.add_argument('--tumor-only', action='store_true', help='종양 슬라이스만 (실험 1)')
    parser.add_argument('--unet', type=Path, required=True, help='U-Net best.pt')
    parser.add_argument('--deeplab', type=Path, required=True, help='DeepLabV3+ best.pt')
    parser.add_argument('--classical-params', type=Path, default=None,
                        help='고전 기법 best_params.json (기본: 실험에 맞는 파일 자동 선택)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n', type=int, default=3, help='유형별 그림 장수')
    parser.add_argument('--cpu-timing-images', type=int, default=50,
                        help='CPU 처리 시간 측정에 쓸 이미지 수 (0이면 생략)')
    args = parser.parse_args()

    # ----- 준비 -----
    if args.data is None:
        from data import get_data_path
        args.data = get_data_path()
    if args.classical_params is None:
        args.classical_params = CLASSICAL_PARAMS_TUMOR_ONLY if args.tumor_only else CLASSICAL_PARAMS_DEFAULT
    for path in (args.unet, args.deeplab, args.classical_params, args.split):
        if not path.is_file():
            parser.error(f'파일을 찾을 수 없습니다: {path}')
    classical_params = json.loads(args.classical_params.read_text(encoding='utf-8'))
    norm = json.loads(args.split.read_text(encoding='utf-8'))['norm']
    fig_dir = args.out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = {'unet': load_model(UNet, args.unet, device),
              'deeplabv3plus': load_model(DeepLabV3Plus, args.deeplab, device)}
    dataset = LGGDataset(args.split, args.data, 'test', tumor_only=args.tumor_only)
    print(f'장치: {device} | 테스트 {len(dataset)}장 | '
          f"{'종양 슬라이스만' if args.tumor_only else '전체 슬라이스'}", flush=True)

    # ----- 슬라이스마다 세 방법 예측 -----
    counters = {m: GlobalCounter() for m in METHODS}
    rows, cache, images, classical_ms = [], [], [], []
    for idx in range(len(dataset)):
        image_t, mask_t = dataset[idx]
        item = dataset.info(idx)
        image = image_t[0].numpy()
        gt = mask_t[0].numpy().astype(bool)
        images.append(image_t)

        # 고전 기법 (원본 FLAIR + 환자별 정규화 값)
        flair = read_flair(Path(args.data) / item['image'])
        bounds = norm[item['patient']]
        start = time.perf_counter()
        pred_c = segment(flair, bounds['low'], bounds['high'], **classical_params)
        classical_ms.append((time.perf_counter() - start) * 1000)
        if pred_c.shape != gt.shape:
            pred_c = cv2.resize(pred_c.astype(np.uint8), gt.shape[::-1],
                                interpolation=cv2.INTER_NEAREST)
        preds = {'classical': pred_c.astype(bool)}

        # 딥러닝 두 모델 (확률 0.5 = logit 0)
        x = image_t[None].to(device)
        for name, model in models.items():
            preds[name] = (model(x) >= 0)[0, 0].cpu().numpy()

        dices = {m: slice_dice(preds[m], gt) for m in METHODS}
        for m in METHODS:
            counters[m].add(preds[m], gt)
        rows.append({'idx': idx, 'patient': item['patient'], 'image': item['image'],
                     'tumor_px': int(gt.sum()), **{f'dice_{m}': round(dices[m], 4) for m in METHODS},
                     **{f'pred_px_{m}': int(preds[m].sum()) for m in METHODS}})
        cache.append((image, gt, preds, dices, item))
        if (idx + 1) % 100 == 0:
            print(f'  {idx + 1}/{len(dataset)}', flush=True)

    # ----- 사례 자동 선택 -----
    tumor = [r for r in rows if r['tumor_px'] >= MIN_TUMOR_PX]
    mean3 = lambda r: np.mean([r[f'dice_{m}'] for m in METHODS])
    picks = {
        'success': sorted(tumor, key=mean3, reverse=True)[:args.n],           # 세 방법 모두 잘함
        'failure': sorted(tumor, key=mean3)[:args.n],                         # 세 방법 모두 어려움
    }
    used = {r['idx'] for chosen in picks.values() for r in chosen}           # 겹치는 사례 제외
    picks['contrast'] = sorted((r for r in tumor if r['idx'] not in used),    # 고전 실패·딥러닝 성공
                               key=lambda r: r['dice_unet'] - r['dice_classical'],
                               reverse=True)[:args.n]
    if not args.tumor_only:                                                   # 빈 슬라이스 고전 오검출
        empty = [r for r in rows if r['tumor_px'] == 0]
        picks['empty_fp'] = sorted(empty, key=lambda r: r['pred_px_classical'], reverse=True)[:args.n]
    for group, chosen in picks.items():
        for rank, r in enumerate(chosen, 1):
            image, gt, preds, dices, item = cache[r['idx']]
            save_panel(fig_dir / f'{group}_{rank}_{Path(item["image"]).stem}.png',
                       image, gt, preds, dices, item)

    # ----- 처리 시간 · 파라미터 수 -----
    timing = {'classical_cpu_ms': float(np.mean(classical_ms))}
    for name, model in models.items():
        if device.type == 'cuda':
            timing[f'{name}_gpu_ms'] = time_model(model, images, device)
        if args.cpu_timing_images:
            cpu_model = model.to('cpu')
            timing[f'{name}_cpu_ms'] = time_model(cpu_model, images, torch.device('cpu'),
                                                  limit=args.cpu_timing_images)
            model.to(device)
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}

    # ----- 저장 -----
    with (args.out / 'per_slice.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    results = {m: dict(zip(('global_dice', 'global_iou'), counters[m].result())) for m in METHODS}
    summary = {
        'scope': 'tumor-positive slices only' if args.tumor_only else 'all slices',
        'test_slices': len(dataset),
        'checkpoints': {'unet': str(args.unet), 'deeplabv3plus': str(args.deeplab)},
        'classical_params': classical_params,
        'results': results,
        'timing_ms_per_image': timing,
        'timing_scope': 'model forward / classical segment only, excludes file reading',
        'parameters': params,
        'figures': {g: [Path(r['image']).stem for r in chosen] for g, chosen in picks.items()},
        'environment': {'device': str(device), 'platform': platform.platform(),
                        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                        'cpu': platform.processor()},
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding='utf-8')

    # ----- 화면 출력 -----
    print('\n방법          Global Dice  Global IoU')
    for m in METHODS:
        print(f"{m:13s} {results[m]['global_dice']:.4f}       {results[m]['global_iou']:.4f}")
    print('\n처리 시간 (ms/이미지): ' + ', '.join(f'{k} {v:.2f}' for k, v in timing.items()))
    print('파라미터 수: ' + ', '.join(f'{k} {v:,}' for k, v in params.items()))
    print(f'저장: {args.out.resolve()}')


if __name__ == '__main__':
    main()