import cv2
import imageio
import torch
import pydicom as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate, zoom
from segment_anything import sam_model_registry, SamPredictor

# Load PET DICOM
def loadPet():
    ds = pd.dcmread("02324177_s2_e_1_BRAIN_DINAMIC_COLINA_AC_FORISI260916")
    pixel_array = ds.pixel_array

    rows, cols = ds.Rows, ds.Columns

    # Frame positions (GE private tag)
    frame_positions_elem = ds.get((0x0055, 0x1002))

    if frame_positions_elem is None:
        raise ValueError("Missing Frame Positions Vector (0055,1002)")

    frame_positions = np.array(frame_positions_elem.value)
    frame_positions = frame_positions.reshape(-1, 3)

    z_positions = frame_positions[:, 2]
    unique_slices = np.unique(z_positions)
    n_slices = len(unique_slices)

    n_total_frames = pixel_array.shape[0]

    if n_total_frames % n_slices != 0:
        raise ValueError("Inconsistent data: frames not divisible by slices")

    n_time = n_total_frames // n_slices

    return pixel_array, unique_slices, n_time, n_slices, rows, cols

# Reshape to 4D (time, slice, rows, cols)
def reshape4D(n_time, n_slices, rows, cols, unique_slices, pixel_array):
    data_4d = pixel_array.reshape(n_time, n_slices, rows, cols)

    sorted_indices = np.argsort(unique_slices)
    data_4d = data_4d[:, sorted_indices, :, :]

    return data_4d

def resize_to(img, target_shape):
    # OpenCV uses (width, height) = (cols, rows)
    target_h, target_w = target_shape

    return cv2.resize(
        img.astype(np.float32),
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR
    )

# GIF generation (3 planes)
def task_1_e(n_time, n_slices, rows, cols, data_4d):
    z_mid = n_slices // 2
    y_mid = rows // 2
    x_mid = cols // 2

    frames = []

    for t in range(n_time):
        vol = data_4d[t]

        axial = vol[z_mid, :, :]
        coronal = np.flip(vol[:, y_mid, :], axis=0)
        sagittal = np.flip(vol[:, :, y_mid], axis=0)

        coronal = zoom(coronal, 2, order=1)
        sagittal = zoom(sagittal, 2, order=1)

        coronal = resize_to(coronal, axial.shape)
        sagittal = resize_to(sagittal, axial.shape)

        fig, axs = plt.subplots(1, 3, figsize=(10, 3))

        vmin = 0
        vmax = np.percentile(vol, 99)

        axs[0].imshow(axial, cmap="hot", vmin=vmin, vmax=vmax)
        axs[0].set_title("Axial")
        axs[0].axis("off")

        axs[1].imshow(coronal, cmap="hot", vmin=vmin, vmax=vmax)
        axs[1].set_title("Coronal")
        axs[1].axis("off")

        axs[2].imshow(sagittal, cmap="hot", vmin=vmin, vmax=vmax)
        axs[2].set_title("Sagittal")
        axs[2].axis("off")

        plt.suptitle(f"Frame {t+1}/{n_time}")

        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]

        frames.append(img)
        plt.close(fig)

    output_gif = "pet_animated.gif"
    imageio.mimsave(output_gif, frames, fps=5)

    print(f"Task 1.e) GIF saved as: {output_gif}")

# PET–MR REGISTRATION (basic, NumPy-based)
def loadMR(data_4d):
    mr_ds = pd.dcmread("15252129_s1_AX_3D_T1__C_FSPGR_FORISI260916")
    mr_img = mr_ds.pixel_array

    if mr_img.ndim == 2:
        mr_img = mr_img[np.newaxis, :, :]

    pet_avg = data_4d.mean(axis=0)

    return mr_img, pet_avg

# Resample PET to MR space
def PET_to_MR(mr_img, pet_avg):
    scale_factors = (
        mr_img.shape[0] / pet_avg.shape[0],
        mr_img.shape[1] / pet_avg.shape[1],
        mr_img.shape[2] / pet_avg.shape[2],
    )

    pet_resampled = zoom(pet_avg, scale_factors, order=1)

    return pet_resampled

# Slice-wise alignment
def orientation_fix(mr_img, pet_resampled):
    mr_img = np.rot90(mr_img, k=2, axes=(1, 2))
    aligned_pet = np.rot90(pet_resampled, k=2, axes=(1, 2))

    mr_img = np.flip(mr_img, axis=0)
    aligned_pet = np.flip(aligned_pet, axis=0)

    return mr_img, aligned_pet

# Generate coronal al sagittal orientations
def get_mip(volume, angle):
    rotated = rotate(volume, angle, axes=(1, 2), reshape=False, order=1)
    coronal = np.max(rotated, axis=1)

    return coronal

# Normalize data of an image
def normalize(img):
    img = img - np.min(img)

    return img / (np.max(img) + 1e-8)

# Image fusion depending on the alpha
def fuse(mr_img, pet_img, alpha=0.5):
    mr_n = normalize(mr_img)
    pet_n = normalize(pet_img)
    
    mr_n = np.stack([mr_n]*3, axis=-1)
    pet_n = plt.cm.hot(pet_n)[..., :3]

    fused = (1 - alpha) * mr_n + alpha * pet_n
    return np.clip(fused, 0, 1)

def get_bounds(image):
    xmin = len(image)
    xmax = 0
    ymin = len(image[0])
    ymax = 0
    th = 100

    for i in range(len(image)):
        for j in range(len(image[i])):
            if image[i][j] >= th:
                if j < xmin:
                    xmin = j
                if j > xmax:
                    xmax = j
                if i < ymin:
                    ymin = i
                if i > ymax:
                    ymax = i
    
    return xmin, ymin, xmax, ymax

def get_center(image):
    xmin, ymin, xmax, ymax = get_bounds(image)

    cropped = image[ymin:ymax, xmin:xmax]

    return cv2.resize(cropped, (256, 256))

def task_2_b(mr_img, aligned_pet, name="mip_rotation.gif"):
    angles = np.linspace(0, 360, 36)
    frames = []

    for idx in range(len(angles)):
        angle = angles[idx]
        mr_cor = get_mip(mr_img, angle)
        pet_cor = get_mip(aligned_pet, angle)

        mr_xmin, mr_xmax = 10, 254
        pet_xmin, pet_xmax = 13, 215

        mr_xmin, mr_ymin, mr_xmax, mr_ymax = get_bounds(mr_cor)
        pet_xmin, pet_ymin, pet_xmax, pet_ymax = get_bounds(pet_cor)
        #print("MR:", mr_xmin, mr_ymin, mr_xmax, mr_ymax)
        #print("PET:", pet_xmin, pet_ymin, pet_xmax, pet_ymax)

        mr_width_real = mr_xmax - mr_xmin
        pet_width_real = pet_xmax - pet_xmin
        mr_height_real = mr_ymax - mr_ymin
        pet_height_real = pet_ymax - pet_ymin

        # automatic widening factor
        width_scale = mr_width_real // pet_width_real
        height_scale = mr_height_real // pet_height_real

        h, w = pet_cor.shape

        # widen PET
        pet_cor = cv2.resize(
            pet_cor.astype(np.float32),
            (int(w * width_scale - 1), int(h * height_scale - 1)),
            interpolation=cv2.INTER_LINEAR
        )

        mr_cor = get_center(mr_cor)
        pet_cor = get_center(pet_cor)

        fus_cor = fuse(mr_cor, pet_cor)

        fig, axs = plt.subplots(3, 1, figsize=(8, 10))

        axs[0].imshow(mr_cor, cmap="gray")
        axs[0].set_title("MR Coronal MIP")
        axs[0].axis("off")

        axs[1].imshow(pet_cor, cmap="hot")
        axs[1].set_title("PET Coronal MIP")
        axs[1].axis("off")

        axs[2].imshow(fus_cor)
        axs[2].set_title("Fusion Coronal (MR + PET)")
        axs[2].axis("off")

        plt.suptitle(f"Rotating MIP - angle {int(angle)}°")

        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]

        frames.append(img)
        plt.close(fig)

    imageio.mimsave(name, frames, fps=10)

    print(f"Task 2.b) GIF saved as: {name}")

# SAVE PET (AXIAL + CORONAL + SAGITTAL)
def reoriented(pet_volume):
    z_mid = pet_volume.shape[0] // 2
    y_mid = pet_volume.shape[1] // 2
    x_mid = pet_volume.shape[2] // 2

    axial = pet_volume[z_mid, :, :]
    axial = np.flip(axial, axis=1)
    coronal = pet_volume[:, y_mid, :]
    sagittal = pet_volume[:, :, x_mid]

    return axial, coronal, sagittal

# Normalize for display
def norm(img):
    img = img - np.min(img)
    return img / (np.max(img) + 1e-8)

# Convert a set of images to a given height and width
def square_image(img, target_h, target_w):
    h, w = img.shape

    pad_h = target_h - h
    pad_w = target_w - w

    # if image is larger, crop center (important safety)
    if pad_h < 0:
        start = (-pad_h) // 2
        img = img[start:start+target_h, :]
        pad_h = 0

    if pad_w < 0:
        start = (-pad_w) // 2
        img = img[:, start:start+target_w]
        pad_w = 0

    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    return cv2.copyMakeBorder(
        img.astype(np.float32),
        top, bottom,
        left, right,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )

# Transform coordinates to the center of a given images
def transform(a, b, original_image):
    return (a + int(original_image.shape[1]/2), b + int(original_image.shape[0]/2))

def manual_bbx(coords, axial_resized, coronal_resized, sagittal_resized):
    # Obtain the coords
    xmin, xmax, ymin, ymax, zmin, zmax = coords

    # Axial orientation
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(axial_resized, cmap="hot")
    axs[0].set_title("Axial")
    axs[0].axis("off")

    rect = plt.Rectangle(
        transform(xmin, ymin, axial_resized),
        xmax,
        ymax,
        edgecolor="cyan",
        facecolor="none",
        linewidth=2
    )
    axs[0].add_patch(rect)

    # Coronal orientation
    axs[1].imshow(coronal_resized, cmap="hot")
    axs[1].set_title("Coronal")
    axs[1].axis("off")

    rect = plt.Rectangle(
        transform(zmin, xmin, coronal_resized),
        zmax,
        xmax,
        edgecolor="cyan",
        facecolor="none",
        linewidth=2
    )
    axs[1].add_patch(rect)

    # Sagittal orientation
    axs[2].imshow(sagittal_resized, cmap="hot")
    axs[2].set_title("Sagittal")
    axs[2].axis("off")

    rect = plt.Rectangle(
        transform(ymin, zmin, sagittal_resized),
        ymax,
        zmax,
        edgecolor="cyan",
        facecolor="none",
        linewidth=2
    )
    axs[2].add_patch(rect)

    # Save the result
    plt.savefig("pet_manually.png", dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()

    print("Task 3.a) manual segmentation saved as: pet_manually.png")

# AI-BASED TUMOR SEGMENTATION (MedSAM on MR Img)
def task_3_b(mr_img):
    # Load MedSAM model
    sam_checkpoint = "medsam_vit_b.pth"
    model_type = "vit_b"
    DEVICE = "cpu"

    # Load model safely (CPU)
    sam = sam_model_registry[model_type](checkpoint=None)
    state_dict = torch.load(sam_checkpoint, map_location="cpu")
    sam.load_state_dict(state_dict)
    sam.to(device=DEVICE)

    predictor = SamPredictor(sam)

    # Select MR slice
    mr_volume = mr_img
    z_mid = mr_volume.shape[0] // 2
    mr_slice = mr_volume[z_mid]

    # Improve MR contrast
    p1, p99 = np.percentile(mr_slice, (1, 99))
    mr_slice_clipped = np.clip(mr_slice, p1, p99)

    mr_norm = (mr_slice_clipped - p1) / (p99 - p1 + 1e-8)
    mr_uint8 = (mr_norm * 255).astype(np.uint8)

    mr_rgb = np.stack([mr_uint8]*3, axis=-1)

    predictor.set_image(mr_rgb)

    # BOUNDING BOX
    input_box = np.array([62, 55, 105, 103])

    # RUN MEDSAM WITH BOX PROMPT
    masks, scores, logits = predictor.predict(
        box=input_box[None, :],
        multimask_output=True
    )

    # Pick best mask (robust choice: largest area)
    areas = [np.sum(m) for m in masks]
    tumor_mask = masks[np.argmax(areas)]

    # post-processing
    kernel = np.ones((5,5), np.uint8)
    tumor_mask = cv2.morphologyEx(tumor_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # VISUALIZATION
    plt.figure(figsize=(6, 6))
    plt.imshow(mr_uint8, cmap="gray")

    # draw box
    plt.plot(
        [input_box[0], input_box[2], input_box[2], input_box[0], input_box[0]],
        [input_box[1], input_box[1], input_box[3], input_box[3], input_box[1]],
        color="lime",
        linewidth=2
    )

    plt.imshow(tumor_mask, alpha=0.5, cmap="jet")
    plt.title("MR Tumor Segmentation (Bounding Box Prompt)")
    plt.axis("off")

    plt.savefig("mr_tumor_segmentation_box.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Task 3.b) box-based segmentation saved as: mr_tumor_segmentation_box.png")

    return tumor_mask

# Evaluation
def evaluation(tumor_mask):
    pred_mask = tumor_mask.astype(bool)

    mr_img_groundtruth = cv2.imread("mr_img_groundtruth.png", cv2.IMREAD_GRAYSCALE)
    gt_mask = cv2.resize(
        mr_img_groundtruth.astype(np.uint8),
        (pred_mask.shape[1], pred_mask.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    gt_mask = (gt_mask > 0).astype(bool)
    pred_mask = pred_mask.astype(bool)

    intersection = np.logical_and(pred_mask, gt_mask).sum()

    print("Precision:", intersection / pred_mask.sum())
    print("Recall:", intersection / gt_mask.sum())
    print("F1-Score:", (2. * intersection) / (pred_mask.sum() + gt_mask.sum()))

    tp = intersection
    tn = np.logical_and(~pred_mask, ~gt_mask).sum()
    fp = np.logical_and(pred_mask, ~gt_mask).sum()
    fn = np.logical_and(~pred_mask, gt_mask).sum()
    print("Accuracy:", (tp + tn) / (tp + tn + fp + fn))

def main():
    # TASK 1.c) Load the dynamic PET study. Rearrange the image’s ‘pixel array’ given by PyDicom based on the headers.
    pixel_array, unique_slices, n_time, n_slices, rows, cols = loadPet()
    print("pixel_array.shape:", pixel_array.shape)
    print("n_slices:", n_slices)
    print("n_time:", n_time)

    # TASK 1.d) Visualize the last frame, and the average of all the frames.
    data_4d = reshape4D(n_time, n_slices, rows, cols, unique_slices, pixel_array)
    print("Final shape:", data_4d.shape)

    # TASK 1.e) Create an animation (e.g. gif file) to display the 3 median planes across the different frames.
    task_1_e(n_time, n_slices, rows, cols, data_4d)

    # Load MR data
    mr_img, pet_avg = loadMR(data_4d)

    # Adapt PET to MR
    pet_resampled = PET_to_MR(mr_img, pet_avg)

    # Fix orientation
    mr_img, pet_img = orientation_fix(mr_img, pet_resampled)

    # TASK 2.b) Create an animation (e.g. gif file) to display a rotating Maximum Intensity Projection on the
    # coronal-sagittal planes, of i) the reference image, ii) the co-registered input image, and iii) an alpha-fusion
    # of both of them.
    task_2_b(mr_img, pet_img)

    # Get axial, coronal and sagittal orientations
    axial, coronal, sagittal = reoriented(pet_img)

    # Normalize the data
    axial = norm(axial)
    coronal = norm(coronal)
    sagittal = norm(sagittal)

    # Resize the images for easier understanding and displacement
    axial_resized = square_image(axial, 256, 256)
    coronal_resized = square_image(coronal, 256, 256)
    sagittal_resized = square_image(sagittal, 256, 256)

    # Manual bounding box
    x_start, y_start, z_start = 11, -13, 15
    x_end, y_end, z_end = 34, -40, 38
    coords = (x_start, x_end, y_start, y_end, z_start, z_end)

    # TASK 3.a) Consider the tumor which is clearly visible in the last frame of the PET image. Manually find its
    # approximate center and bounding box.
    manual_bbx(coords, axial_resized, coronal_resized, sagittal_resized)

    # TASK 3.b) Use an AI general-purpuse segmentation model (e.g. nnInteractive, SAMed-2, SAT, MedSAM2, etc.) to
    # obtain a semi-automatic tumor segmentation algorithm that only uses the MR image, and either the bounding box,
    # the centroid of the tumor or a textual prompt.
    result = task_3_b(mr_img)

    # TASK 3.c) Visualize the segmented Tumor mask on the image. Assess the correctness of the algorithm, numerically
    # and visually
    evaluation(result)

if __name__=="__main__":
    main()