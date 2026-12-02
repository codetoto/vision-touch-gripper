"""RGB/255 inference; perturbation dispersion is not calibrated uncertainty."""
import numpy as np
from PIL import Image, ImageEnhance


def predict_image(image, checkpoint, roi=(0., 0., 1., 1.)):
    import torch
    from models import load_model
    x0, y0, x1, y1 = roi
    if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
        raise ValueError('관심 영역의 시작 좌표는 끝 좌표보다 작아야 합니다.')
    torch.set_num_threads(2)
    model, meta = load_model(checkpoint, 'fcn_resnet50', False, torch.device('cpu'))
    image = image.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    ys, xs = slice(int(y0*224), max(int(y0*224)+1, int(y1*224))), slice(int(x0*224), max(int(x0*224)+1, int(x1*224)))
    predictions = []
    maps = None
    with torch.inference_mode():
        for brightness in [1., .9, 1.1]:
            pixels = np.asarray(ImageEnhance.Brightness(image).enhance(brightness), dtype=np.float32)/255.
            tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0)
            output = model(tensor)[0].cpu().numpy()
            if output.shape != (3, 224, 224) or not np.isfinite(output).all():
                raise ValueError('모델 출력이 올바르지 않습니다.')
            if maps is None:
                maps = output
            predictions.append(np.median(output[:, ys, xs], axis=(1, 2)))
    return np.asarray(predictions)[0], np.std(predictions, axis=0), maps, meta
