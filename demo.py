"""발표용 데모: 테스트 슬라이스를 한 장씩 넘기며 세 방법의 분할 결과를 보여준다.

화면 한 줄 = [입력 FLAIR | 정답 | 고전 기법 | U-Net | DeepLabV3+]
초록 = 일치, 빨강 = 과검출, 파랑 = 미검출. 방법마다 Dice와 처리 시간(ms)을 표시한다.
사례는 results_compare_exp2/per_slice.csv(전체 슬라이스 평가 결과)에서 자동으로 고른다.

실행
    python demo.py --data ./kaggle_3m

조작
    스페이스 = 일시정지/재개, → 또는 d = 다음, ← 또는 a = 이전, q 또는 Esc = 종료
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from baseline_v2 import segment
from compare import load_model, overlay, slice_dice
from dataset import LGGDataset
from deeplabv3plus import DeepLabV3Plus
from preprocess import read_flair
from unet import UNet

# =====================================================================
# 설정값
# =====================================================================
UNET_CKPT = Path('results_unet_batchdice_lr1e-4/best.pt')          # 전체 슬라이스 학습
DEEPLAB_CKPT = Path('results_deeplabv3plus/best.pt')
CLASSICAL_PARAMS = Path('고전기법(baseline) 결과/results_flair/best_params.json')
PER_SLICE = Path('results_compare_exp2/per_slice.csv')
METHODS = ('classical', 'unet', 'deeplabv3plus')
TITLES = ('Input FLAIR', 'Ground truth', 'Classical', 'U-Net', 'DeepLabV3+')
WINDOW = 'Brain MRI tumor segmentation demo'


# =====================================================================
# 보여줄 사례 고르기
# =====================================================================
def pick_cases(csv_path, n=2):
    """성공 → 고전 실패·딥러닝 성공 → U-Net·DeepLab 차이 → 작은 종양 → 빈 슬라이스 과검출 순서."""
    with csv_path.open(encoding='utf-8-sig') as f:
        rows = [{**r, 'idx': int(r['idx']), 'tumor_px': int(r['tumor_px']),
                 **{f'dice_{m}': float(r[f'dice_{m}']) for m in METHODS},
                 'pred_px_classical': int(r['pred_px_classical'])} for r in csv.DictReader(f)]
    tumor = [r for r in rows if r['tumor_px'] >= 100]
    mean3 = lambda r: np.mean([r[f'dice_{m}'] for m in METHODS])
    used, cases = set(), []

    def take(label, candidates, key, n, reverse=True):
        for r in sorted((c for c in candidates if c['idx'] not in used), key=key, reverse=reverse)[:n]:
            used.add(r['idx'])
            cases.append((label, r['idx']))

    take('Success: all methods find the tumor', tumor, mean3, n)
    take('Classical fails, deep learning succeeds', tumor,
         lambda r: r['dice_unet'] - r['dice_classical'], n)
    take('U-Net outperforms DeepLabV3+', tumor,
         lambda r: r['dice_unet'] - r['dice_deeplabv3plus'], max(n - 1, 1))
    take('Small tumor: hard for every method', [r for r in rows if 100 <= r['tumor_px'] < 500],
         mean3, max(n - 1, 1), reverse=False)
    take('No tumor: classical over-detects bright tissue', [r for r in rows if r['tumor_px'] == 0],
         lambda r: r['pred_px_classical'], n)
    return cases


# =====================================================================
# 한 장 예측 + 처리 시간
# =====================================================================
@torch.no_grad()
def predict(idx, dataset, models, device, data_root, norm, params):
    image_t, mask_t = dataset[idx]
    item = dataset.info(idx)
    gt = mask_t[0].numpy().astype(bool)
    preds, ms = {}, {}

    # ----- 고전 기법 -----
    flair = read_flair(Path(data_root) / item['image'])
    bounds = norm[item['patient']]
    start = time.perf_counter()
    pred_c = segment(flair, bounds['low'], bounds['high'], **params)
    ms['classical'] = (time.perf_counter() - start) * 1000
    if pred_c.shape != gt.shape:
        pred_c = cv2.resize(pred_c.astype(np.uint8), gt.shape[::-1], interpolation=cv2.INTER_NEAREST)
    preds['classical'] = pred_c.astype(bool)

    # ----- 딥러닝 두 모델 -----
    x = image_t[None].to(device)
    for name, model in models.items():
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms[name] = (time.perf_counter() - start) * 1000
        preds[name] = (out >= 0)[0, 0].cpu().numpy()

    dices = {m: slice_dice(preds[m], gt) for m in METHODS}
    return image_t[0].numpy(), gt, preds, dices, ms, item


# =====================================================================
# 화면 그리기
# =====================================================================
def draw(image, gt, preds, dices, ms, item, label, pos, total, device, scale):
    gray = np.rint(image * 255).clip(0, 255).astype(np.uint8)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tiles = [gray_bgr, cv2.cvtColor(gt.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)]
    tiles += [overlay(gray_bgr, preds[m], gt) for m in METHODS]
    panel = np.hstack(tiles)
    panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    w = int(gray.shape[1] * scale)

    # ----- 위쪽: 사례 설명 -----
    top = np.full((70, panel.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(top, f'[{pos}/{total}]  {label}', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    name = f"{item['patient']}  slice #{Path(item['image']).stem.rsplit('_', 1)[-1]}  " \
           f"tumor {int(gt.sum())} px  |  device: {device.type.upper()}"
    cv2.putText(top, name, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)

    # ----- 칸 제목 + 방법별 Dice·시간 -----
    head = np.full((60, panel.shape[1], 3), 35, dtype=np.uint8)
    for col, title in enumerate(TITLES):
        cv2.putText(head, title, (col * w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    for col, m in enumerate(METHODS, start=2):
        cv2.putText(head, f'Dice {dices[m]:.2f} | {ms[m]:.1f} ms', (col * w + 10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 200), 1, cv2.LINE_AA)

    # ----- 아래쪽: 색 범례 -----
    legend = np.full((36, panel.shape[1], 3), 20, dtype=np.uint8)
    x = 12
    for color, text in (((0, 255, 0), 'match'), ((0, 0, 255), 'false positive'), ((255, 0, 0), 'missed')):
        cv2.rectangle(legend, (x, 12), (x + 16, 26), color, -1)
        cv2.putText(legend, text, (x + 24, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                    cv2.LINE_AA)
        x += 40 + len(text) * 10
    cv2.putText(legend, 'space: pause  |  <- ->: prev/next  |  q: quit', (panel.shape[1] - 430, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
    return np.vstack((top, head, panel, legend))


# =====================================================================
# 메인
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=None, help='kaggle_3m 경로')
    parser.add_argument('--split', type=Path, default=Path('splits/split.json'))
    parser.add_argument('--seconds', type=float, default=5.0, help='한 장당 보여줄 시간')
    parser.add_argument('--n', type=int, default=3, help='사례 유형별 장수 (클수록 영상이 길어짐)')
    parser.add_argument('--scale', type=float, default=1.4, help='화면 배율 (창이 잘리면 1.0)')
    parser.add_argument('--cpu', action='store_true', help='GPU가 있어도 CPU로 실행')
    args = parser.parse_args()

    # ----- 준비 -----
    if args.data is None:
        from data import get_data_path
        args.data = get_data_path()
    for path in (UNET_CKPT, DEEPLAB_CKPT, CLASSICAL_PARAMS, PER_SLICE, args.split):
        if not path.is_file():
            parser.error(f'파일을 찾을 수 없습니다: {path}')
    params = json.loads(CLASSICAL_PARAMS.read_text(encoding='utf-8'))
    norm = json.loads(args.split.read_text(encoding='utf-8'))['norm']
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    models = {'unet': load_model(UNet, UNET_CKPT, device),
              'deeplabv3plus': load_model(DeepLabV3Plus, DEEPLAB_CKPT, device)}
    dataset = LGGDataset(args.split, args.data, 'test')
    cases = pick_cases(PER_SLICE, args.n)
    print(f'장치: {device} | 보여줄 사례 {len(cases)}장', flush=True)

    # ----- 준비 운동 (첫 실행이 느려서 시간이 튀는 것 방지) -----
    for _ in range(5):
        predict(cases[0][1], dataset, models, device, args.data, norm, params)

    # ----- 한 장씩 보여주기 -----
    frames = [draw(*predict(idx, dataset, models, device, args.data, norm, params),
                   label, pos, len(cases), device, args.scale)
              for pos, (label, idx) in enumerate(cases, 1)]
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    pos, paused = 0, False
    while True:
        cv2.imshow(WINDOW, frames[pos])
        key = cv2.waitKeyEx(0 if paused else int(args.seconds * 1000))
        if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(' '):
            paused = not paused
        elif key in (ord('a'), 2424832):                # ← (윈도우 방향키 코드)
            pos = max(pos - 1, 0)
        elif key == -1 or key in (ord('d'), 2555904):   # 시간 경과 또는 →
            if pos == len(frames) - 1 and key == -1:
                paused = True                           # 마지막 장에서 멈춤
            else:
                pos = min(pos + 1, len(frames) - 1)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()