"""Generate the PNG test images used by the parity tests.

PNG (lossless) is used on purpose: the browser and OpenCV decode a PNG to the
exact same pixels, so any difference between the JS port and the Python
package comes from the port and not from two different JPEG decoders.

Usage:
    python test/make_test_images.py [--card path/to/run_test_card.jpg]

`run_test_card.jpg` is the sample photo from the DocAligner repository
(docs/run_test_card.jpg). The other images are synthetic documents with known
ground-truth corners, written to test/images/ground_truth.json.
"""
import argparse
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'images')

WORDS = ('invoice total amount date payment terms account number reference '
         'customer address quantity description price tax subtotal balance '
         'signature contract agreement section clause party hereby').split()


def make_page(rng, w=850, h=1100):
    page = np.full((h, w, 3), (238, 242, 244), np.uint8)
    cv2.rectangle(page, (60, 60), (w - 60, 150), (90, 60, 30), -1)
    cv2.putText(page, 'DOCUMENT', (80, 125), cv2.FONT_HERSHEY_DUPLEX, 1.6,
                (245, 245, 245), 2, cv2.LINE_AA)
    y = 200
    while y < h - 80:
        x = 60
        while True:
            word = WORDS[rng.integers(len(WORDS))]
            (tw, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
            if x + tw > w - 60:
                break
            cv2.putText(page, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (40, 40, 40), 1, cv2.LINE_AA)
            x += tw + 14
        y += rng.integers(32, 44)
    return page


def make_background(rng, w, h, base, amp=18):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (xx / w * 0.6 + yy / h * 0.4)[..., None] * 30
    noise = rng.normal(0, amp, (h // 4 + 1, w // 4 + 1, 3)).astype(np.float32)
    noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.5), (w, h))
    bg = np.array(base, np.float32)[None, None] + grad + noise
    return np.clip(bg, 0, 255).astype(np.uint8)


def composite(bg, page, quad):
    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, np.float32(quad))
    size = (bg.shape[1], bg.shape[0])
    warped = cv2.warpPerspective(page, m, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, size)
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    out = bg.astype(np.float32) * (1 - mask) + warped.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--card', help='path to DocAligner docs/run_test_card.jpg')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261126)
    truth = {}

    cases = [
        # name, (w, h), background BGR, corners TL TR BR BL (None = no page)
        ('synth_desk_landscape', (1280, 960), (40, 70, 110),
         [[402, 118], [905, 160], [958, 842], [330, 805]]),
        ('synth_portrait_phone', (720, 1280), (60, 60, 64),
         [[150, 230], [590, 175], [640, 1060], [95, 1110]]),
        ('synth_large', (2400, 1800), (30, 90, 140),
         [[700, 260], [1660, 330], [1760, 1560], [610, 1500]]),
        ('synth_light_bg', (1024, 768), (180, 186, 190),
         [[300, 90], [700, 110], [730, 680], [270, 660]]),
        ('synth_partial', (1000, 750), (50, 80, 60),
         [[260, -140], [760, -90], [800, 600], [220, 640]]),
        ('synth_no_document', (800, 600), (45, 75, 105), None),
    ]
    for name, (w, h), base, quad in cases:
        img = make_background(rng, w, h, base)
        if quad is not None:
            img = composite(img, make_page(rng), quad)
        cv2.imwrite(os.path.join(OUT, name + '.png'), img)
        truth[name + '.png'] = {'width': w, 'height': h, 'corners': quad}
        print('wrote', name + '.png', (w, h))

    if args.card:
        img = cv2.imread(args.card, cv2.IMREAD_COLOR)
        cv2.imwrite(os.path.join(OUT, 'card_photo.png'), img)
        truth['card_photo.png'] = {'width': img.shape[1],
                                   'height': img.shape[0], 'corners': None}
        print('wrote card_photo.png', img.shape[1::-1])

    with open(os.path.join(OUT, 'ground_truth.json'), 'w') as f:
        json.dump(truth, f, indent=1)


if __name__ == '__main__':
    main()
