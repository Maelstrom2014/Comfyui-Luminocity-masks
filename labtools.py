import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter, ImageOps, ImageChops
from PIL.ImageCms import profileToProfile

def adjust_lab_levels(image, black_level, mid_level, white_level):
    """
    Adjusts the levels of an image in LAB color space.

    Args:
        image: The input image in BGR format (OpenCV default).
        black_level: The black level adjustment (0-255).  Raises the darkest parts.
        mid_level: The mid-level adjustment (typically around 1.0, can range, affects contrast).
                    Values < 1 darken mids, values > 1 lighten mids.
        white_level: The white level adjustment (0-255). Lowers the brightest parts.

    Returns:
        The adjusted image in BGR format.  Returns original image if any error occurs.
    """
    try:
        # Convert BGR to LAB
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        # Split LAB channels
        l_channel, a_channel, b_channel = cv2.split(lab_image)

        # Apply levels adjustments to L channel  (Lightness)
        l_channel = np.clip((l_channel.astype(np.float32) - black_level) * (255.0 / (white_level-black_level) if white_level != black_level else 1.0), 0, 255).astype(np.uint8)   # Prevent division by zero



        # --- Mid-level contrast adjustment (using a curve)---
        # A more sophisticated approach compared to simple scaling.
        mid_point = 127.5  # Center of the range
        l_channel = np.clip(mid_point + (l_channel.astype(np.float32) - mid_point) * mid_level, 0, 255).astype(np.uint8)



        # Merge back the LAB channels
        lab_image = cv2.merge((l_channel, a_channel, b_channel))

        # Convert back to BGR
        adjusted_image = cv2.cvtColor(lab_image, cv2.COLOR_LAB2BGR)

        return adjusted_image


    except Exception as e: # More robust error handling
        print(f"Error during LAB adjustment: {e}")
        return image # Return original image to prevent crashes

def photoshop_like_lab_adjustment(image, shadows, midtones, highlights, output_white=255, output_black=0):
    """
    Adjusts the levels of an image in LAB color space, similar to Photoshop's levels adjustment.

    Args:
        image: The input image in BGR format (OpenCV default).
        shadows: Input black level (0-255).  Raises the shadows / dark areas.
        midtones: Mid-tone adjustment (0.01-9.99). Affects contrast like a gamma curve. 1.0 is neutral.
        highlights: Input white level (0-255). Lowers the highlights / bright areas.
        output_white: Output white level (0-255).  Sets the maximum brightness.
        output_black: Output black level (0-255). Sets the minimum brightness.

    Returns:
        The adjusted image in BGR format, or the original if there's an error.
    """

    try:
        # Convert BGR to LAB
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_image)

        # --- Photoshop-like Levels Adjustment ---
        # 1. Input Levels Mapping:
        l_channel = np.clip((l_channel.astype(np.float32) - shadows) * (255.0 / (highlights - shadows) if highlights != shadows else 1), 0, 255)

        # 2. Midtone (Gamma) Adjustment:
        midtones = 1.0 / midtones  # Photoshop uses the inverse for midtones
        l_channel = np.clip(255 * (l_channel / 255)**midtones, 0, 255)  # Gamma correction

        # 3. Output Levels Mapping:
        l_channel = np.clip((l_channel.astype(np.float32) * ((output_white - output_black) / 255.0 ) if 255 != 0 else 1) + output_black, 0, 255).astype(np.uint8)
        #Merge and convert back
        lab_image = cv2.merge((l_channel, a_channel, b_channel))
        adjusted_image = cv2.cvtColor(lab_image, cv2.COLOR_LAB2BGR)

        return adjusted_image

    except Exception as e:
        print(f"Error during LAB adjustment: {e}")
        return image  # Return original on error


# def adjust_saturation_vibrance_lab(image, saturation_factor, vibrance_factor):
#     """
#     Adjusts the saturation and vibrance of an image in LAB color space.
#
#     Args:
#         image: Input image (BGR format).
#         saturation_factor: Multiplier for saturation (1.0 = no change, >1.0 increases, <1.0 decreases).
#         vibrance_factor: Multiplier for vibrance (1.0 = no change, >1.0 increases, <1.0 decreases).  Vibrance increases saturation more for less saturated colors.
#
#     Returns:
#         Adjusted image (BGR format).  Returns the original image if an error occurs.
#     """
#
#
#     try:
#         # Convert image to LAB
#         lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)
#
#         # Adjust Saturation
#         a = a.astype(np.float32)
#         b = b.astype(np.float32)
#         a *= saturation_factor
#         b *= saturation_factor
#         a = np.clip(a, -128, 127).astype(np.uint8)  # Clip to valid LAB range
#         b = np.clip(b, -128, 127).astype(np.uint8)
#
#
#         # # Adjust Vibrance (based on original saturation)
#         # original_saturation = np.sqrt(a**2 + b**2).astype(np.float32) # per-pixel original saturation
#         # vibrance_boost = (1 - original_saturation/128.0) * vibrance_factor * original_saturation # boost is higher for less saturated pixels
#         # a = a + (a / original_saturation * vibrance_boost).astype(np.uint8)
#         # b = b + (b / original_saturation * vibrance_boost).astype(np.uint8)
#         #
#         # a = np.clip(a, -128, 127).astype(np.uint8)  # Clip again after vibrance adjustment
#         # b = np.clip(b, -128, 127).astype(np.uint8)
#
#         # Merge channels and convert back to BGR
#         merged_lab = cv2.merge([l, a, b])
#         adjusted_image = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
#         return adjusted_image
#
#     except Exception as e:  # Handle potential errors like incorrect input format
#         print(f"Error adjusting image: {e}")
#         return image

def adjust_saturation_lab(image, saturation_factor):
    """Adjusts the saturation of an image in LAB color space.

    Args:
        image: The input image in BGR format (as read by OpenCV).
        saturation_factor: The saturation multiplier. Values between 0 and 2 are expected, where 1 means no change.
                            Values below 1 reduce saturation, while values above 1 increase it.

    Returns:
        The image with adjusted saturation, in BGR format.
        Or None if the saturation_factor is invalid or if there's an issue with the image conversion.
    """

    # if not 0 <= saturation_factor <= 4:
    #     print("Error: Saturation factor must be between 0 and 2.")
    #     return None

    try:  # Handle potential conversion errors
        #rgb = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        #lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    except Exception as e:
        print(f"Error during color conversion: {e}")
        return None

    l_channel, a_channel, b_channel = cv2.split(lab_image)

    # # Find the white point in the original image (BGR)
    # bgr_white_point = np.max(image, axis=(0, 1))
    #
    # # Convert white point to LAB
    # lab_white_point = cv2.cvtColor(np.uint8([[bgr_white_point]]), cv2.COLOR_BGR2LAB)[0][0]

    # Calculate the mean 'a' and 'b' values for white balance preservation
    # a_channel=a_channel-128
    # b_channel=b_channel-128

    a=a_channel
    b=b_channel
#    print(f'min A={np.min(a)},max A={np.max(a)}')
#    print(f'min B={np.min(b)},max B={np.max(b)}')

    mean_a = np.mean(a)
    mean_b = np.mean(b)
    #mean_a = np.median(a)
    #mean_b = np.median(b)
    #mean_a =0
    #mean_b =0
    # Scale the A and B channels to enhance saturation
#    a = (a - mean_a) * saturation_factor + mean_a
#    b = (b - mean_b) * saturation_factor + mean_b

    # Adjust saturation, ensuring values stay within 0-255
    a = np.clip(a + (a - mean_a) * (saturation_factor - 1), 0, 255).astype(np.uint8)
    b = np.clip(b + (b - mean_b) * (saturation_factor - 1), 0, 255).astype(np.uint8)

    # Ensure 'a' and 'b' values are within the valid range [-128, 127]

    # a = np.clip(a, -128, 127).astype(np.int8)  # Important clipping and casting
    # b = np.clip(b, -128, 127).astype(np.int8)  # Important clipping and casting

    # Ensure 'a' and 'b' values are within the valid range [-128, 127]
    a = np.clip(a, 0, 255).astype(np.uint8)  # Important clipping and casting
    b = np.clip(b, 0, 255).astype(np.uint8)  # Important clipping and casting

    print(f'min A={np.min(a)},max A={np.max(a)}')
    print(f'min B={np.min(b)},max B={np.max(b)}')

    # a_channel = np.clip((a_channel.astype(np.int16)  * saturation_factor) + lab_white_point[1], 0,
    #                     255).astype(np.uint8)
    # b_channel = np.clip((b_channel.astype(np.int16)  * saturation_factor) + lab_white_point[2], 0,
    #                     255).astype(np.uint8)


    merged_lab = cv2.merge([l_channel, a, b])
    bgr_image = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    return bgr_image

def adjust_saturation_lab2(image, saturation_factor):
    # Convert to LAB color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    print(np.amax(s), np.amin(s), s.dtype)

    # set vibrance
    #vibrance = 1.4

    # create 256 element non-linear LUT for sigmoidal function
    # see https://en.wikipedia.org/wiki/Sigmoid_function
    xval = np.arange(0, 256)
    lut = (255 * np.tanh(saturation_factor * xval / 255) / np.tanh(1) + 0.5).astype(np.uint8)

    # apply lut to saturation channel
    new_s = cv2.LUT(s, lut)

    # combine new_s with original h and v channels
    new_hsv = cv2.merge([h, new_s, v])

    new_hsv=np.clip(new_hsv, 0, 255).astype(np.uint8)

    # convert back to BGR
    result = cv2.cvtColor(new_hsv, cv2.COLOR_HSV2BGR)
    return result
# def adjust_saturation_lab(image, saturation_factor):
#     """Adjusts the saturation of an image in LAB color space.
#
#     Args:
#         image: Input image in BGR format (OpenCV default).
#         saturation_factor: A float value between 0 and 2.
#                            0 means no color (grayscale),
#                            1 means no change,
#                            and 2 means double the saturation.
#
#     Returns:
#         The image with adjusted saturation, in BGR format.
#         Returns the original image if saturation_factor is invalid.
#     """
#
#     if not 0 <= saturation_factor <= 2:
#         print("Saturation factor must be between 0 and 2.")
#         return image
#
#     # Convert BGR to LAB
#     lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
#
#     # Split LAB channels
#     l_channel, a_channel, b_channel = cv2.split(lab_image)
#
#     # Find the white point (maximum L value)
#     #  A more sophisticated approach could consider a perceptual white point
#     # or allow the user to specify one. This simplified version avoids
#     # needing another input parameter.
#     l_max = np.max(l_channel)  # Using max L in the image
#
#     # Normalize a and b channels with respect to the white point *before* applying factor
#     a_channel = a_channel.astype(np.float32) * (saturation_factor / l_max)
#     b_channel = b_channel.astype(np.float32) * (saturation_factor / l_max)
#
#     # Clip to valid range after scaling to avoid wrapping artifacts
#     a_channel = np.clip(a_channel, -128, 127).astype(np.uint8)
#     b_channel = np.clip(b_channel, -128, 127).astype(np.uint8)
#
#     # Merge back the channels
#     lab_adjusted = cv2.merge([l_channel, a_channel, b_channel])
#
#     # Convert back to BGR
#     bgr_adjusted = cv2.cvtColor(lab_adjusted, cv2.COLOR_LAB2BGR)
#
#     return bgr_adjusted

def lab_clahe_contrast(image, clipLimit=2.0, tile=8):
    # https://stackoverflow.com/questions/39308030/how-do-i-increase-the-contrast-of-an-image-in-python-opencv
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    # Applying CLAHE to L-channel
    # feel free to try different values for the limit and grid size:

    #clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tile, tile))
    print(tile)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(int(tile), int(tile)))
    #clahe = cv2.createCLAHE(clipLimit=2.0, tile)
    cl = clahe.apply(l_channel)

    # merge the CLAHE enhanced L-channel with the a and b channel
    limg = cv2.merge((cl, a, b))

    # Converting image from LAB Color model to BGR color spcae
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # Stacking the original image with the enhanced image
    #result = np.hstack((image, enhanced_img))
    return enhanced_img

# def adjust_hue_lab(image, hue_shift):
#     """Adjusts the hue of an image in LAB color space using OpenCV.
#
#     Args:
#         image: The input image as a NumPy array (BGR format).
#         hue_shift: The amount to shift the hue (in degrees).  Positive values shift clockwise, negative counter-clockwise.
#
#     Returns:
#         The hue-adjusted image in BGR format, or None if an error occurs.
#     """
#     try:
#         # Convert BGR to LAB
#         lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
#
#         # Split LAB channels
#         l, a, b = cv2.split(lab_image)
#
#         # Convert 'a' and 'b' to polar coordinates (for hue and saturation)
#         # Note:  OpenCV uses a slightly different representation where hue is scaled 0-255, not 0-360.
#         h, s = cv2.cartToPolar(a.astype(np.float32), b.astype(np.float32), angleInDegrees=False) # angleInDegrees=False for 0-255 range
#
#         # Adjust the hue channel
#         h += hue_shift * (255.0 / 360.0)   # Scale hue shift appropriately
#
#         # Ensure hue remains within the valid range [0, 255] by using modulo
#         h = np.mod(h, 255)
#
#         # Convert back to Cartesian coordinates (a and b channels)
#         a, b = cv2.polarToCart(h, s, angleInDegrees=False)  # angleInDegrees=False
#
#         # Convert back to uint8 (necessary for merging)
#         a = np.clip(a, 0, 255).astype(np.uint8)
#         b = np.clip(b, 0, 255).astype(np.uint8)
#
#         # Merge the LAB channels back together
#         lab_adjusted = cv2.merge([l, a, b])
#
#         # Convert back to BGR color space
#         bgr_adjusted = cv2.cvtColor(lab_adjusted, cv2.COLOR_LAB2BGR)
#
#         return bgr_adjusted
#
#     except Exception as e:
#         print(f"Error adjusting hue: {e}")
#         return None

def adjust_hue(image, hue_shift):
    """Adjusts the hue of an image using OpenCV.

    Args:
        image: The input image as a NumPy array (BGR format).
        hue_shift: The amount of hue shift to apply (in degrees).
                    Positive values shift towards red, negative towards blue.
                    Typically in the range [-180, 180].

    Returns:
        The hue-adjusted image as a NumPy array (BGR format), or None if an error occurred.
    """


    try:
        # Convert the image to HSV color space
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Adjust the hue channel
        hsv_image[:, :, 0] = (hsv_image[:, :, 0] + hue_shift) % 180  # Ensure hue stays within [0, 180]

        # Convert back to BGR color space
        adjusted_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
        return adjusted_image
    except Exception as e:  # Handle potential errors like incorrect image format
        print(f"Error adjusting hue: {e}")
        return None

def automatic_white_balance(img):
    """
    Performs automatic white balancing using the Gray World assumption.

    Args:
        img: Input BGR image (NumPy array).

    Returns:
        White balanced BGR image (NumPy array).
        Or None if the image could not be processed.
    """
    try:
        # Convert to float32 for more precise calculations
        img = img.astype(np.float32)

        # Calculate average BGR values
        avg_b, avg_g, avg_r = cv2.mean(img)[:3]

        # Calculate scaling factors based on the Gray World assumption (average color should be gray)
        scale_b = (avg_r + avg_g + avg_b) / (3 * avg_b)
        scale_g = (avg_r + avg_g + avg_b) / (3 * avg_g)
        scale_r = (avg_r + avg_g + avg_b) / (3 * avg_r)


        # Apply scaling to each channel
        img[:, :, 0] *= scale_b  # Blue channel
        img[:, :, 1] *= scale_g  # Green channel
        img[:, :, 2] *= scale_r  # Red channel

        # Clip values to prevent overflow (0-255 for uint8)
        img = np.clip(img, 0, 255)

        # Convert back to uint8
        return img.astype(np.uint8)
    except Exception as e: # Catch potential errors like incorrect image format
        print(f"Error during white balance: {e}")
        return None


def unsharp_mask_lab(image, sigma=1.0, strength=1.5):
    """
    Apply unsharp masking to enhance local contrast.

    Args:
        image: Input image (BGR format).
        sigma: Standard deviation for Gaussian blur.
        strength: Strength of the sharpening effect.

    Returns:
        Enhanced image in BGR format.
    """
    # Convert the image to LAB color space
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Split into L, A, and B channels
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    # Apply Gaussian blur to the L channel
    blurred = cv2.GaussianBlur(l_channel, (0, 0), sigma)

    # Calculate the sharpened L channel
    sharpened_l = cv2.addWeighted(l_channel, 1.0 + strength, blurred, -strength, 0)

    # Merge the sharpened L channel with the original A and B channels
    lab_image_enhanced = cv2.merge((sharpened_l, a_channel, b_channel))

    # Convert back to BGR color space
    enhanced_image = cv2.cvtColor(lab_image_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_image


def local_mean_variance_adjustment(image, window_size=15, contrast_factor=1.5):
    """
    Enhance local contrast by adjusting local mean and variance.

    Args:
        image: Input image (BGR format).
        window_size: Size of the local neighborhood (odd integer).
        contrast_factor: Controls the strength of contrast enhancement.

    Returns:
        Enhanced image in BGR format.
    """
    # Convert the image to LAB color space
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Split into L, A, and B channels
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    # Normalize the L channel to the range [0, 1]
    l_channel = l_channel.astype(np.float32) / 255.0

    # Compute the local mean and variance using a box filter
    local_mean = cv2.boxFilter(l_channel, -1, (window_size, window_size), normalize=True)
    local_mean_sq = cv2.boxFilter(l_channel ** 2, -1, (window_size, window_size), normalize=True)
    local_variance = np.maximum(local_mean_sq - local_mean ** 2, 0)

    # Adjust the local contrast
    enhanced_l = local_mean + contrast_factor * (l_channel - local_mean) / np.sqrt(local_variance + 1e-6)

    # Clip values to the range [0, 1] and convert back to [0, 255]
    enhanced_l = np.clip(enhanced_l, 0, 1) * 255.0
    enhanced_l = enhanced_l.astype(np.uint8)

    # Merge the enhanced L channel with the original A and B channels
    lab_image_enhanced = cv2.merge((enhanced_l, a_channel, b_channel))

    # Convert back to BGR color space
    enhanced_image = cv2.cvtColor(lab_image_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_image

def split_6_colors(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define color ranges (adjust these as needed)
    color_ranges = {
        "magenta": ([150, 50, 50], [170, 255, 255]),  # Magenta range
        "blue": ([100, 50, 50], [140, 255, 255]),  # Blue range
        "cyan": ([80, 50, 50], [100, 255, 255]),  # Cyan range
        "green": ([40, 50, 50], [80, 255, 255]),  # Green range
        "yellow": ([20, 50, 50], [40, 255, 255]),  # Yellow range
        "red": ([0, 50, 50], [20, 255, 255]),  # Red range (and wrap-around)
    }

    channels = []
    for color_name, (lower, upper) in color_ranges.items():

        # Handle wraparound for red (combine both ranges)
        if color_name == "red":
            mask1 = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask2 = cv2.inRange(hsv, np.array(color_ranges["red"][1][0]), np.array(color_ranges["red"][1][1]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))

        channel = cv2.bitwise_and(image, image, mask=mask)
        print(f'{color_name} channel min/max: {np.min(channel)}/{np.max(channel)}')
        channels.append(channel)

    return channels

def make_skin_mask(image):
    # https://nalinc.github.io/blog/2018/skin-detection-python-opencv/
    min_YCrCb = np.array([0,133,77],np.uint8)
    max_YCrCb = np.array([235,173,127],np.uint8)

    # # define the upper and lower boundaries of the HSV pixel
    # # intensities to be considered 'skin' (OTHER IMPLEMENTATION)
    # https://pyimagesearch.com/2014/08/18/skin-detection-step-step-example-using-python-opencv/
    # lower = np.array([0, 48, 80], dtype="uint8")
    # upper = np.array([20, 255, 255], dtype="uint8")

    # Get pointer to video frames from primary device
    image=cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    imageYCrCb = cv2.cvtColor(image,cv2.COLOR_BGR2YCR_CB)
    skinRegionYCrCb = cv2.inRange(imageYCrCb,min_YCrCb,max_YCrCb)

    skinYCrCb = cv2.bitwise_and(image, image, mask = skinRegionYCrCb)

    #out=cv2.cvtColor(image,cv2.COLOR_YCR_CB2BGR)
    out=skinYCrCb
    return out

def make_blue_ch_overlay_contrast(image, blue_ch_overlay_contrast):

    im = Image.fromarray(image).convert('RGB')

    source = im.split()
    out=[]
    for band in [0, 1, 2]:
        out.append(source[2])
    out_mask = Image.merge('RGB', out)

    #out_mask_mod=int(list(out_mask.getdata())*abs(blue_ch_overlay_contrast))

    #out_mask.putdata(out_mask_mod)

    #out_mask=ImageChops.constant(out_mask, int(abs(blue_ch_overlay_contrast)/255))
    #out_mask=ImageChops.constant(out_mask, 100)

    if blue_ch_overlay_contrast>0:
        out=ImageChops.overlay(im,out_mask)
    else:
        out_mask=ImageChops.invert(out_mask)
        out = ImageChops.overlay(im, out_mask)

    out=Image.blend(im, out, abs(blue_ch_overlay_contrast))

    out=np.array(out)

    return out


# need to test and fix some inputs
def split_and_adjust_channels(image_path):
    """
    Splits an image into 8 simulated channels based on luminance ranges
    and allows for HSL adjustments for each channel.

    Args:
        image_path: Path to the input image.

    Returns:
        A NumPy array representing the recombined image after adjustments,
        or None if the image cannot be loaded.
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for consistent color processing
        if img is None:
            return None

        # Convert to HLS color space
        hls_img = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)

        # Define luminance ranges for the 8 channels  (Adjust these as needed)
        ranges = [(0, 15), (15, 30), (30, 60), (60, 120), (120, 180), (180, 210), (210, 240), (240, 255)]

        adjusted_channels = []

        for start, end in ranges:
            # Create a mask for the current luminance range
            mask = cv2.inRange(hls_img[:, :, 1], start, end)

            # Extract the channel based on the mask
            channel = cv2.bitwise_and(hls_img, hls_img, mask=mask)

            # Get user input for HSL adjustments (replace with your preferred method)
            h_adjust = float(input(f"Enter Hue adjustment for range {start}-{end}: "))
            s_adjust = float(input(f"Enter Saturation adjustment for range {start}-{end}: "))
            l_adjust = float(input(f"Enter Luminance adjustment for range {start}-{end}: "))

            # Apply adjustments (ensure values stay within valid ranges)
            channel[:, :, 0] = np.clip(channel[:, :, 0] + h_adjust, 0, 179).astype(np.uint8)  # Hue 0-179
            channel[:, :, 1] = np.clip(channel[:, :, 1] + s_adjust, 0, 255).astype(np.uint8)
            channel[:, :, 2] = np.clip(channel[:, :, 2] + l_adjust, 0, 255).astype(np.uint8)

            adjusted_channels.append(channel)

        # Recombine the adjusted channels.  Simple addition works since the masks are mutually exclusive.
        final_hls = np.sum(adjusted_channels, axis=0).astype(np.uint8)  # astype is very important here!

        # Convert back to RGB color space
        final_rgb = cv2.cvtColor(final_hls, cv2.COLOR_HLS2RGB)

        return final_rgb

    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def adjust_blue_saturation(image, saturation_factor):
    """
    Adjusts the saturation of the blue channel in an image, mimicking
    Camera Raw's "Blue Primary Saturation" adjustment.

    Args:
        image: Input image (BGR format).
        saturation_factor:  A float representing the saturation adjustment.
                            1.0 means no change, values > 1.0 increase
                            saturation, and values < 1.0 decrease saturation.

    Returns:
        The image with adjusted blue saturation (BGR format).
    """

    # Convert to HSV for saturation manipulation
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Split HSV channels
    h, s, v = cv2.split(hsv_image)

    # Create a mask for blue hues  (adjust the ranges as needed)
    lower_blue = np.array([100, 50, 50])  # Adjust these lower bounds
    upper_blue = np.array([140, 255, 255])# Adjust these upper bounds
    blue_mask = cv2.inRange(hsv_image, lower_blue, upper_blue)


    # Modify saturation of the blue pixels
    s_blue = s.astype(np.float32)  # Convert to float for accurate calculations
    s_blue[blue_mask == 255] = np.clip(s_blue[blue_mask == 255] * saturation_factor, 0, 255)  # Clip to avoid overflow
    s = s_blue.astype(np.uint8)


    # Merge back HSV channels
    hsv_image = cv2.merge([h, s, v])

    # Convert back to BGR
    result_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

    return result_image

def adjust_blue_saturation2(image, saturation_factor):
    """
    Adjusts the saturation of the blue channel in an image, similar to Camera Raw's blue primary saturation.

    Args:
        image: The input image as a NumPy array (BGR).
        saturation_factor: The saturation adjustment factor.
                           Values > 1 increase saturation, < 1 decrease it, and 1 keeps it unchanged.

    Returns:
        The image with adjusted blue saturation.
    """

    # Convert to HSV color space for easier saturation manipulation
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Split the HSV channels
    h, s, v = cv2.split(hsv_image)

    # Create a mask for blue hues (adjust range as needed, this is approximate)
    # Note: HSV hues are in degrees/2, so 120 in OpenCV corresponds to 240 degrees.
    lower_blue = np.array([110, 0, 0])
    upper_blue = np.array([130, 255, 255])  # Wider range to include more blueish hues.

    blue_mask = cv2.inRange(hsv_image, lower_blue, upper_blue)

    # Modify saturation only where the blue mask is true
    s = np.where(blue_mask, np.clip(s * saturation_factor, 0, 255).astype(np.uint8), s)  #.astype(np.uint8) ensures proper data type

    # Merge the channels back
    hsv_image = cv2.merge([h, s, v])

    # Convert back to BGR
    adjusted_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

    return adjusted_image