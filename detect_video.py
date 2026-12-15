from HRNet import get_net
from synthetic_detector import load_for_inference
import torch
from torchvision.transforms import transforms
import cv2
from io import BytesIO
from PIL import Image
import os
import numpy as np
import argparse
import dlib
from utils import load_checkpoint
from tqdm import tqdm
from torch import nn


def predict_with_model(image, model, post_function=nn.Softmax(dim=1), original_face=None):
    """Score a BGR X-Ray window and an optional full-resolution BGR face crop."""
    device = next(model.parameters()).device
    window = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    preprocessed_image = transforms.ToTensor()(window).unsqueeze(0).to(device)

    # Model prediction
    with torch.no_grad():
        rgb = cv2.cvtColor(image if original_face is None else original_face, cv2.COLOR_BGR2RGB)
        synthetic_rgb = transforms.ToTensor()(rgb).unsqueeze(0).to(preprocessed_image.device)
        mask, output = model(preprocessed_image, synthetic_rgb)
    output = post_function(output)

    # Cast to desired
    _, prediction = torch.max(output, 1)  # argmax
    prediction = prediction.item()

    return int(prediction), output, mask


def get_boundingbox(face, width, height, scale=1.7, minsize=None):
    """
    Expects a dlib face to generate a quadratic bounding box.
    :param face: dlib face class
    :param width: frame width
    :param height: frame height
    :param scale: bounding box size multiplier to get a bigger face region
    :param minsize: set minimum bounding box size
    :return: x, y, bounding_box_size in opencv form
    """
    x1 = face.left()
    y1 = face.top()
    x2 = face.right()
    y2 = face.bottom()
    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    if minsize:
        if size_bb < minsize:
            size_bb = minsize
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

    # Check for out of bounds, x-y top left corner
    x1 = max(int(center_x - size_bb // 2), 0)
    y1 = max(int(center_y - size_bb // 2), 0)
    # Check for too big bb size for given x, y
    size_bb = min(width - x1, size_bb)
    size_bb = min(height - y1, size_bb)

    return x1, y1, size_bb


def standardize_frame(frame):
    """Match the swap classifier's 512-pixel letterbox and JPEG quality 75."""
    height, width = frame.shape[:2]
    scale = 512 / max(width, height)
    size = (round(width * scale), round(height * scale))
    left, top = (512 - size[0]) // 2, (512 - size[1]) // 2
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    canvas = Image.new("RGB", (512, 512))
    canvas.paste(image.resize(size, Image.LANCZOS), (left, top))
    with BytesIO() as buffer:
        canvas.save(buffer, format="JPEG", quality=75)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.array(decoded), scale, left, top


def test_full_image_network(video_path, model, output_path, start_frame=0, end_frame=None):
    print('Starting: {}'.format(video_path))

    # Read and write
    reader = cv2.VideoCapture(video_path)

    video_fn = os.path.splitext(os.path.basename(video_path))[0] + '.avi'
    os.makedirs(output_path, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    fps = reader.get(cv2.CAP_PROP_FPS)
    num_frames = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None

    # Face detector
    face_detector = dlib.get_frontal_face_detector()

    # Text variables
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    font_scale = 1

    # Frame numbers and length of output video
    frame_num = 0
    assert start_frame < num_frames - 1
    end_frame = end_frame if end_frame else num_frames
    pbar = tqdm(total=end_frame - start_frame)

    while reader.isOpened():
        _, image = reader.read()
        if image is None:
            break
        frame_num += 1

        if frame_num < start_frame:
            continue
        pbar.update(1)

        # Image size
        height, width = image.shape[:2]

        # Init output writer
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(output_path, video_fn), fourcc, fps,
                                     (height, width)[::-1])
        # Locate the largest face on the standardized frame used by the v3 head.
        rgb, scale, left, top = standardize_frame(image)
        faces = face_detector(rgb, 1)
        if len(faces):
            face = max(faces, key=lambda f: f.width() * f.height())
            x, y, size = get_boundingbox(face, 512, 512, scale=2.0)
            context = cv2.resize(rgb[y:y + size, x:x + size], (317, 317))
            cropped_face = cv2.cvtColor(context[60:316, 30:286], cv2.COLOR_RGB2BGR)

            # Keep the synthetic branch on original pixels, before JPEG encoding.
            sx, sy, side = get_boundingbox(face, 512, 512)
            x0, x1 = max(0, round((sx - left) / scale)), min(width, round((sx + side - left) / scale))
            y0, y1 = max(0, round((sy - top) / scale)), min(height, round((sy + side - top) / scale))
            original_face = image[y0:y1, x0:x1]
            if not original_face.size:
                original_face = cropped_face
            prediction, output, mask = predict_with_model(cropped_face, model, original_face=original_face)
            mask = (mask.detach().cpu().numpy()[0] * 255).astype(np.uint8)
            mask = np.transpose(mask, (1, 2, 0))
            mask = np.repeat(mask, repeats=3, axis=2)
            # ------------------------------------------------------------------

            # Undo the 317-pixel crop and letterboxing before overlaying the mask.
            canvas = np.zeros((317, 317, 3), dtype=np.uint8)
            canvas[60:316, 30:286] = mask
            overlay = np.zeros_like(rgb)
            overlay[y:y + size, x:x + size] = cv2.resize(canvas, (size, size))
            active = overlay[top:top + round(height * scale), left:left + round(width * scale)]
            image = cv2.addWeighted(image, 1.0, cv2.resize(active, (width, height)), 0.5, 0)
            label = 'fake' if prediction == 1 else 'real'
            color = (0, 255, 0) if prediction == 0 else (0, 0, 255)
            cv2.putText(image, f'{label} p(fake)={output[0, 1].item():.2f}',
                        (x0, max(30, y0)), font_face, font_scale, color, thickness, 2)

        # Show
        cv2.imshow('test', image)
        cv2.waitKey(33)  # About 30 fps
        writer.write(image)
        if frame_num >= end_frame:
            break
    reader.release()
    pbar.close()
    if writer is not None:
        writer.release()
        print('Finished! Output saved under {}'.format(output_path))
    else:
        print('Input video file was empty')


def main(args):
    devices = [torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')]
    net = get_net(cfg_file='HRNet/hrnet_config/experiments/cls_hrnet_w18_sgd_lr5e-2_wd1e-4_bs32_x100.yaml',
                  devices=devices)

    new_state_dict = load_checkpoint(os.path.join(args.ckpt_dir, 'best_model.pth.tar'), devices)[0]
    net.load_state_dict(new_state_dict)
    net = load_for_inference(net, args, devices[0])
    net.eval()

    output_path = args.output_dir
    os.makedirs(output_path, exist_ok=True)

    test_full_image_network(video_path=args.video,
                            model=net,
                            output_path=args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--swap-head', help='Override the run or bundled Face X-Ray swap classifier')
    parser.add_argument('--synthetic-checkpoint', help='Override the paired EfficientNet checkpoint')
    parser.add_argument('--ckpt_dir', type=str, help='Directory of checkpoint')
    parser.add_argument('-v', '--video', type=str, help='Video to detect')
    parser.add_argument('-o', '--output_dir', type=str, default='./detect_result',
                        help='Directory to output the result')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)
