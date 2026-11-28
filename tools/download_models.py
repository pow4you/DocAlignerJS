"""Download the DocAligner ONNX models into models/.

The `docaligner-docsaid` wheel does not ship the models; it downloads them
from the authors' Google Drive on first use. This script fetches the same
files by the same file IDs (see src/models.js), so the repository does not
have to store them.

    python tools/download_models.py [lcnet100 fastvit_t8 ...]
"""
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {
    'lcnet100': ('lcnet100_h_e_bifpn_256_fp32.onnx', '1IlbLPkCv-TdaBLOPh_4J97P1_KHYYJ7a', 4767987),
    'fastvit_t8': ('fastvit_t8_h_e_bifpn_256_fp32.onnx', '1W88oOkHjMza6xXbDxrG8k_C-Tf2aYKJ4', 13167814),
    'fastvit_sa24': ('fastvit_sa24_h_e_bifpn_256_fp32.onnx', '14vUH77v6yGg7zFctUgcT6BzV5Iisg4Dl', 83084930),
    'lcnet050': ('lcnet050_p_multi_decoder_l3_d64_256_fp32.onnx', '1J7cRuupeEIudYrH_CCSV9WvFfu9JM_qU', 4911217),
}
URL = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'


def main():
    names = sys.argv[1:] or list(MODELS)
    out_dir = os.path.join(ROOT, 'models')
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        file, file_id, size = MODELS[name]
        dst = os.path.join(out_dir, file)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            print(f'{name}: already present')
            continue
        print(f'{name}: downloading {size / 1e6:.1f} MB ...', flush=True)
        tmp = dst + '.part'
        with urllib.request.urlopen(URL.format(file_id)) as res, open(tmp, 'wb') as f:
            while chunk := res.read(1 << 20):
                f.write(chunk)
        got = os.path.getsize(tmp)
        if got != size:
            os.remove(tmp)
            raise SystemExit(f'{name}: expected {size} bytes, got {got} (Google Drive may have served an HTML page)')
        os.replace(tmp, dst)
        print(f'{name}: ok')
    print('fp16 copies (the JS default) are made from these with: python tools/convert_fp16.py')


if __name__ == '__main__':
    main()
