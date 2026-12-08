import gc
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from flask_wtf import FlaskForm
from flask_bootstrap import Bootstrap
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField, SelectField
from wtforms.validators import InputRequired
from PIL import Image, ImageFilter
from torchvision import transforms
import io

# Import your existing AdaIN code
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization, calc_mean_std


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
Bootstrap(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    mode = SelectField(
        'Style Mode',
        choices=[
            ('nst', 'Neural Style Transfer (Paintings / Sketches)'),
            ('anime', 'Anime / Illustration Mode (Ghibli / Cartoon)'),
        ],
        default='nst',
    )
    submit = SubmitField('Transfer Style')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_RENDER = os.environ.get("RENDER", "").lower() == "true"
if IS_RENDER:
    torch.set_num_threads(1)

encoder = VGGEncoder(os.path.join(BASE_DIR, 'vgg_normalised.pth')).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(os.path.join(BASE_DIR, 'experiment', 'final_exp', 'decoder_final.pth'), map_location=device, weights_only=False))

encoder.eval()
decoder.eval()
gc.collect()

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def _gram_matrix(feat):
    b, c, h, w = feat.size()
    f = feat.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def _tv_loss(img):
    return (torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])) +
            torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])))


def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    print(f"Starting style transfer with alpha={alpha}...")
    alpha = max(0.0, min(1.0, float(alpha)))

    work_size = 256 if IS_RENDER else 384
    work_transform = transforms.Compose([
        transforms.Resize(work_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor()
    ])
    content_t = work_transform(content_image).unsqueeze(0).to(device)
    style_t = work_transform(style_image).unsqueeze(0).to(device)

    if alpha == 0.0:
        return content_t

    with torch.no_grad():
        c_feats = encoder(content_t, is_test=False)
        s_feats = encoder(style_t, is_test=False)

        stylized_feats = adaptive_instance_normalization(c_feats[-1], s_feats[-1])
        blended_feats = alpha * stylized_feats + (1.0 - alpha) * c_feats[-1]
        init_img = decoder(blended_feats).clamp(0, 1)
        if init_img.shape != content_t.shape:
            init_img = F.interpolate(init_img, size=content_t.shape[2:], mode="bilinear", align_corners=False)

    if IS_RENDER:
        # On Render free tier (512MB RAM / 0.1 vCPU), skip autograd refinement to prevent OOM and 502 timeouts
        _, _, h, w = init_img.shape
        scale = 512.0 / min(h, w)
        out_h, out_w = int(round(h * scale)), int(round(w * scale))
        stylized_image = F.interpolate(init_img, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(0, 1)
        gc.collect()
        print("Style transfer finished (Render low-memory mode).")
        return stylized_image

    # Multi-layer VGG Gram & content refinement to remove decoder artifacts and sharpen style textures
    s_grams = [_gram_matrix(f).detach() for f in s_feats]
    c_target_4 = c_feats[3].detach()
    c_target_3 = c_feats[2].detach()

    opt_img = init_img.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([opt_img], lr=0.025)
    style_weights = [1.0, 1.0, 1.0, 1.0]
    style_scale = 3e5 * alpha

    for _ in range(25):
        optimizer.zero_grad()
        out_feats = encoder(opt_img.clamp(0, 1), is_test=False)
        c_loss = F.mse_loss(out_feats[3], c_target_4) + 0.5 * F.mse_loss(out_feats[2], c_target_3)
        s_loss = 0.0
        for f, sg, w in zip(out_feats, s_grams, style_weights):
            s_loss = s_loss + w * F.mse_loss(_gram_matrix(f), sg)
        loss = c_loss + style_scale * s_loss + 0.5 * _tv_loss(opt_img)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            opt_img.clamp_(0, 1)

    # Upscale cleanly to 512px short side
    _, _, h, w = opt_img.shape
    scale = 512.0 / min(h, w)
    out_h, out_w = int(round(h * scale)), int(round(w * scale))
    stylized_image = F.interpolate(opt_img.detach(), size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(0, 1)

    print("Style transfer finished.")
    return stylized_image


def _bilateral_filter_torch(img_t, kernel_size=5, sigma_spatial=2.0, sigma_color=0.14):
    """Fast vectorized bilateral filter on [1, C, H, W] tensor in [0, 1]."""
    pad = kernel_size // 2
    b, c, h, w = img_t.shape
    coords = torch.arange(-pad, pad + 1, dtype=img_t.dtype, device=img_t.device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    spatial_w = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_spatial ** 2)).view(1, 1, -1, 1, 1)

    padded = F.pad(img_t, (pad, pad, pad, pad), mode="reflect")
    patches = padded.unfold(2, kernel_size, 1).unfold(3, kernel_size, 1)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous().view(b, c, kernel_size * kernel_size, h, w)

    center = img_t.unsqueeze(2)
    color_diff = ((patches - center) ** 2).sum(dim=1, keepdim=True)
    color_w = torch.exp(-color_diff / (2.0 * sigma_color ** 2))

    weights = spatial_w * color_w
    out = (patches * weights).sum(dim=2) / (weights.sum(dim=2) + 1e-8)
    return out.clamp(0, 1)


def _soft_color_transfer(content_np, style_np, strength=0.55):
    """Transfer overall warm/cool color tone from style to content without haloing."""
    c_mean = content_np.mean(axis=(0, 1), keepdims=True)
    c_std = content_np.std(axis=(0, 1), keepdims=True) + 1e-6
    s_mean = style_np.mean(axis=(0, 1), keepdims=True)
    s_std = style_np.std(axis=(0, 1), keepdims=True) + 1e-6
    matched = (content_np - c_mean) * (0.6 + 0.4 * (s_std / c_std)) + (0.65 * c_mean + 0.35 * s_mean)
    matched = np.clip(matched, 0.0, 1.0)
    return np.clip((1.0 - strength) * content_np + strength * matched, 0.0, 1.0)


def anime_style_transfer(content_image, style_image, alpha):
    """Edge-preserving bilateral smoothing, cel-shading, ink outlines, and soft style color grading."""
    alpha = max(0.0, min(1.0, float(alpha)))
    w, h = content_image.size
    work_scale = (320.0 if IS_RENDER else 384.0) / min(w, h)
    ww, wh = int(round(w * work_scale)), int(round(h * work_scale))
    c_pil = content_image.resize((ww, wh), Image.BICUBIC)
    s_pil = style_image.resize((256, 256), Image.BICUBIC)

    c_np = np.asarray(c_pil, dtype=np.float32) / 255.0
    if alpha == 0.0:
        out_t = torch.from_numpy(c_np).permute(2, 0, 1).unsqueeze(0)
        out_scale = 512.0 / min(w, h)
        return F.interpolate(out_t, size=(int(round(h * out_scale)), int(round(w * out_scale))), mode="bicubic", align_corners=False).clamp(0, 1)

    s_np = np.asarray(s_pil, dtype=np.float32) / 255.0
    toned_np = _soft_color_transfer(c_np, s_np, strength=0.55 * alpha)

    t = torch.from_numpy(toned_np).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        for _ in range(3):
            t = _bilateral_filter_torch(t, kernel_size=5, sigma_spatial=2.0, sigma_color=0.14)

    smooth_np = t.squeeze(0).permute(1, 2, 0).numpy()
    levels = 10.0
    quant = np.round(smooth_np * levels) / levels
    cel_np = np.clip((1.0 - 0.35 * alpha) * smooth_np + (0.35 * alpha) * quant, 0.0, 1.0)

    gray = 0.299 * smooth_np[:, :, 0] + 0.587 * smooth_np[:, :, 1] + 0.114 * smooth_np[:, :, 2]
    gray_pil = Image.fromarray((gray * 255).astype(np.uint8))
    blur1 = np.asarray(gray_pil.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
    blur2 = np.asarray(gray_pil.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float32) / 255.0
    dog = blur1 - blur2
    edge_mask = np.clip(1.0 - np.maximum(0.0, -dog - 0.012) * 18.0, 0.25, 1.0)
    edge_mask = (1.0 - alpha * 0.85) + (alpha * 0.85) * edge_mask

    ink_color = np.array([0.12, 0.09, 0.08], dtype=np.float32)
    out_np = np.clip(cel_np * edge_mask[:, :, None] + ink_color[None, None, :] * (1.0 - edge_mask[:, :, None]), 0.0, 1.0)
    out_t = torch.from_numpy(out_np).permute(2, 0, 1).unsqueeze(0)
    out_scale = 512.0 / min(w, h)
    return F.interpolate(out_t, size=(int(round(h * out_scale)), int(round(w * out_scale))), mode="bicubic", align_corners=False).clamp(0, 1)


def save_image(image, path):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)



@app.route('/health')
def health():
    return 'ok', 200


@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):
                content_filename = secure_filename(form.content.data.filename)
                form.content.data.save(os.path.join(app.config['UPLOAD_FOLDER'], content_filename))
                form.content_path.data = content_filename
        else:
            content_filename = form.content_path.data

        if form.style.data and form.style.data.filename:
            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)
                form.style.data.save(os.path.join(app.config['UPLOAD_FOLDER'], style_filename))
                form.style_path.data = style_filename
        else:
            style_filename = form.style_path.data

        if content_filename and style_filename:
            content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
            style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
            
            try:
                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')

                alpha = float(form.alpha.data)
                if form.mode.data == 'anime':
                    stylized_image = anime_style_transfer(content_image, style_image, alpha)
                else:
                    stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha, device)

                result_filename = f"stylized_{int(time.time())}_{content_filename}"
                result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
                save_image(stylized_image, result_path)
                
                result_image = result_filename
            except Exception as e:
                error = str(e)
            finally:
                gc.collect()
    else:
        if not content_filename:
            error = 'Please upload content image'
        if not style_filename:
            error = 'Please upload style image'

    return render_template('index.html', form=form, result_image=result_image, content_image=content_filename,
                           style_image=style_filename, error=error)


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'examples'), filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)






