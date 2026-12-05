#  splines
# https://me.jonathanlurie.fr/canvasSpliner/examples/
# https://github.com/jonathanlurie/canvasSpliner?tab=readme-ov-file
import cv2 as cv
import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
import torch
import PIL
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter, ImageOps, ImageChops
from PIL.ImageCms import profileToProfile
import os
from scipy import signal
from scipy.special import comb
import matplotlib.pyplot as plt
import math
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import scipy.interpolate as spi
import skimage
from .labtools import *

class Sqresize:
    """
    A example node

    Class methods
    -------------
    INPUT_TYPES (dict):
        Tell the main program input parameters of nodes.

    Attributes
    ----------
    RETURN_TYPES (`tuple`): 
        The type of each element in the output tulple.
    RETURN_NAMES (`tuple`):
        Optional: The name of each output in the output tulple.
    FUNCTION (`str`):
        The name of the entry-point method. For example, if `FUNCTION = "execute"` then it will run Example().execute()
    OUTPUT_NODE ([`bool`]):
        If this node is an output node that outputs a result/image from the graph. The SaveImage node is an example.
        The backend iterates on these output nodes and tries to execute all their parents if their parent graph is properly connected.
        Assumed to be False if not present.
    CATEGORY (`str`):
        The category the node should appear in the UI.
    execute(s) -> tuple || None:
        The entry point method. The name of this method must be the same as the value of property `FUNCTION`.
        For example, if `FUNCTION = "execute"` then this method's name must be `execute`, if `FUNCTION = "foo"` then it must be `foo`.
    """
    def __init__(self):
        pass
    
    @classmethod
    def INPUT_TYPES(s):
        """
            Return a dictionary which contains config for all input fields.
            Some types (string): "MODEL", "VAE", "CLIP", "CONDITIONING", "LATENT", "IMAGE", "INT", "STRING", "FLOAT".
            Input types "INT", "STRING" or "FLOAT" are special values for fields on the node.
            The type can be a list for selection.

            Returns: `dict`:
                - Key input_fields_group (`string`): Can be either required, hidden or optional. A node class must have property `required`
                - Value input_fields (`dict`): Contains input fields config:
                    * Key field_name (`string`): Name of a entry-point method's argument
                    * Value field_config (`tuple`):
                        + First value is a string indicate the type of field or a list for selection.
                        + Secound value is a config for type "INT", "STRING" or "FLOAT".
        """
        return {
            "required": {
                "image": ("IMAGE",),
                "blur_size": ("INT", {
                    "default": 51, 
                    "min": 0, #Minimum value
                    "max": 500, #Maximum value
                }),
                "feathering_size": ("INT", {
                    "default": 20, 
                    "min": 0, #Minimum value
                    "max": 100, #Maximum value
                }),

#                "float_field": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
#                "print_to_screen": (["enable", "disable"],),
#                "string_field": ("STRING", {
#                    "multiline": False, #True if you want the field to look like the one on the ClipTextEncode node
#                    "default": "Hello World!"
#                }),
            },
        }

    RETURN_TYPES = ("IMAGE","MASK",)


    FUNCTION = "pad_fill"

    #OUTPUT_NODE = False

    CATEGORY = "MaelstromTools"

    def pad_fill(self, image, blur_size, feathering_size):

        print('Image shape:', image.shape)
        batch_size, height, width, channels = image.shape
        if (blur_size % 2) == 0:
            blur_size=blur_size+1            

        for b in range(batch_size):
            tensor_img = image[b].numpy()
            tensor_img = (tensor_img * 255).astype(np.uint8)    
            mask_blur_size=feathering_size
            if height>width:
                lr_pad=int((height-width)/2)

                # add padding borders
                #  dst = cv.copyMakeBorder(src, top, bottom, left, right, borderType, None, value)
                dst = cv.copyMakeBorder(tensor_img, 0, 0, int(lr_pad), int(lr_pad), cv.BORDER_REPLICATE, None, 0)
                
                print('numbers of colors', dst[5,5])
                # bluring input image
                blurred_img = cv2.GaussianBlur(dst, (blur_size, blur_size), 0)

                # make mask for borders
                mask = np.zeros((dst.shape[0], dst.shape[0], 3), dtype=np.uint8)
                mask = cv2.rectangle(mask, (int(lr_pad),0), (width+int(lr_pad),height), (255, 255,255), -1)
                
                #convert to PIL image
                mask_pil = Image.fromarray(mask).convert('L')        # From cv to pillow and to 8bit mask
                mask_pil_blur = mask_pil.filter(ImageFilter.GaussianBlur(mask_blur_size))
                #mask_pil_blur = ImageChops.invert(mask_pil_blur)

                im1 = Image.fromarray(dst)                        
                im2=Image.fromarray(blurred_img.astype('uint8'), 'RGB')

                #making composite with smoothed mask
                out_pil = Image.composite(im1, im2, mask_pil_blur)
               
                print('out_pil mode and type: ', out_pil.getbands); 

                result = torch.zeros(batch_size, height, width+(lr_pad*2), channels )
                result_mask=torch.zeros_like(result)

            else:
                tb_pad=int((width-height)/2)                         
                dst = cv.copyMakeBorder(tensor_img, tb_pad, tb_pad, 0, 0, cv.BORDER_REPLICATE, None, 0)

                blurred_img = cv2.GaussianBlur(dst, (blur_size, blur_size), 0)
                mask = np.zeros((dst.shape[1], dst.shape[1], 3), dtype=np.uint8)
                mask = cv2.rectangle(mask, (0, int(tb_pad)+mask_blur_size), (width, int(tb_pad)+height-mask_blur_size), (255, 255,255), -1)

               #convert to PIL image
                mask_pil = Image.fromarray(mask).convert('L')        # From cv to pillow and to 8bit mask
                mask_pil_blur = mask_pil.filter(ImageFilter.GaussianBlur(mask_blur_size))
                #mask_pil_blur = ImageChops.invert(mask_pil_blur)

                im1 = Image.fromarray(dst)                        
                im2=Image.fromarray(blurred_img.astype('uint8'), 'RGB')

                #making composite with smoothed mask
                out_pil = Image.composite(im1, im2, mask_pil_blur)




                result = torch.zeros(batch_size, height+(tb_pad*2), width, channels )
                result_mask=torch.zeros_like(result)

            
            #result_mask[b]=torch.from_numpy(np.asarray(.convert('RGB')))
#            result[b] = torch.tensor(np.array(dst)) / 255.0
            
                   
            result[b] = torch.tensor(np.array(out_pil) / 255.0 )        
            result_mask[b] = torch.tensor(np.array(mask_pil_blur.convert('RGB')) / 255.0)

#        batch_size, height, width, channels = image.shape

        print('out torch shape:', result.shape)
        return (result,result_mask,)

class LumMasks:
    """
    A example node

    Class methods
    -------------
    INPUT_TYPES (dict): 
        Tell the main program input parameters of nodes.

    Attributes
    ----------
    RETURN_TYPES (`tuple`): 
        The type of each element in the output tulple.
    RETURN_NAMES (`tuple`):
        Optional: The name of each output in the output tulple.
    FUNCTION (`str`):
        The name of the entry-point method. For example, if `FUNCTION = "execute"` then it will run Example().execute()
    OUTPUT_NODE ([`bool`]):
        If this node is an output node that outputs a result/image from the graph. The SaveImage node is an example.
        The backend iterates on these output nodes and tries to execute all their parents if their parent graph is properly connected.
        Assumed to be False if not present.
    CATEGORY (`str`):
        The category the node should appear in the UI.
    execute(s) -> tuple || None:
        The entry point method. The name of this method must be the same as the value of property `FUNCTION`.
        For example, if `FUNCTION = "execute"` then this method's name must be `execute`, if `FUNCTION = "foo"` then it must be `foo`.
    """
    def __init__(self):
#        pass
        self.type = "temp"
    
    @classmethod
    def INPUT_TYPES(s):
        """
            Return a dictionary which contains config for all input fields.
            Some types (string): "MODEL", "VAE", "CLIP", "CONDITIONING", "LATENT", "IMAGE", "INT", "STRING", "FLOAT".
            Input types "INT", "STRING" or "FLOAT" are special values for fields on the node.
            The type can be a list for selection.

            Returns: `dict`:
                - Key input_fields_group (`string`): Can be either required, hidden or optional. A node class must have property `required`
                - Value input_fields (`dict`): Contains input fields config:
                    * Key field_name (`string`): Name of a entry-point method's argument
                    * Value field_config (`tuple`):
                        + First value is a string indicate the type of field or a list for selection.
                        + Secound value is a config for type "INT", "STRING" or "FLOAT".
        """
        return {
            "required": {
                "image": ("IMAGE",),
#                "image2mask": ("IMAGE",),                
#                "int_field": ("INT", {
#                    "default": 0, 
#                    "min": 0, #Minimum value
#                    "max": 100, #Maximum value
#                    "step": 64 #Slider's step
#                }),
#                "float_field": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "lum_channel": (["ALL","R", "G", "B", "Magenta", "Cyan", "Yellow", "Skin_tone"],{"default": "ALL"}),
                "lum_mask": (["(A) DARK", "(B) MID-DARK", "(C) CENTER","(D) MID-LIGHT", "(E) LIGHT",
                "[0] STRICT DARK","[1] STRICT","[2] STRICT","[3] STRICT","[4] STRICT","[5] STRICT CENTER","[6] STRICT","[7] STRICT","[8] STRICT","[9] STRICT","[10] STRICT LIGHT",
                "L WIDE", "L2","L3","L4", "L5", "L6 NARROW", "M","M2", "M3","M4","M5 WIDE",
                'D WIDE', 'D2','D3','D4', 'D5', 'D6 NARROW',
                "SATURATION", "SATURATION_INVERT","WHITE"],{"default": "(C) CENTER"}),

                "lum_mask_gain": ("FLOAT", {"default": 1, "min": 0, "max": 1, "step": 0.01}),
                "norm_image_for_mask": (["no", "yes"],{"default": "no"}),
#                "lum_maskEQ": (["no", "yes"],{"default": "no"}),
                "lum_mask_smooth": ("INT", { "default": 0, "min": 0, "max": 100 }),
                "make_info_image": (["no", "yes"], {"default": "yes"}),
#                "lum_mask_gamma": ("FLOAT", { "default": 1, "min": 0.2, "max": 2.6, "step": 0.1 }),
#                "string_field": ("STRING", {
#                    "multiline": False, #True if you want the field to look like the one on the ClipTextEncode node
#                    "default": "Hello World!"
#                }),
            },
#              "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("IMAGE","MASK", "IMAGE")
    RETURN_NAMES = ("IMAGE","LUM_MASK","INFO_IMAGE")

    FUNCTION = "LumMasks"

#    OUTPUT_NODE = False
    OUTPUT_NODE = True

    CATEGORY = "MaelstromTools"

    # def apply_lut(self, tensor_img, lut_x, lut_y):
    #     tensor_img = image[b].numpy()
    #     tensor_img = (tensor_img * 255).astype(np.uint8)
    #     pil_im = Image.fromarray(tensor_img).convert('L')
    #     out_img=apply_curve(lut_x, lut_y,tensor_img)
    #     out_img=out_img.convert('L')
    #     return out_img


    def LumMasks(self, image, lum_mask_smooth, lum_mask, lum_channel, lum_mask_gain, norm_image_for_mask, make_info_image):
#        print(f"""Your input contains:
#                int_field: {int_field}
#                Maelstrom 2023
#            """)
        print('Image shape:', image.shape)

        lut_x = np.linspace(0, 255, 256)
        lut_x = lut_x.astype(int)

        result = torch.zeros_like(image)
        result_mask = torch.zeros_like(image)
        if lum_channel=="ALL":
                print('Process all channels for making mask')
#                for b in range(batch_size):

                    #pil_im = Image.fromarray(tensor_img).convert('L')
        elif lum_channel=="R":
                print('Process Red channel for making mask')                   
        elif lum_channel=="G":
                print('Process Green channel for making mask')                   
        elif lum_channel=="B":
                print('Process Blue channel for making mask')
        elif lum_channel=="Magenta":
                print('Process Magenta channel for making mask')
        elif lum_channel=="Cyan":
                print('Process Cyan channel for making mask')
        elif lum_channel=="Yellow":
                print('Process Yellow channel for making mask')
        elif lum_channel=="Skin_tone":
                print('Process Skin_tone for making mask')


        else:
                print('Process UNKNOWN for making mask, ERROR')                   
                return (image,)

        batch_size, height, width, channels = image.shape
        if batch_size==1:
            tensor_img = image[0].numpy()
            tensor_img = (tensor_img * 255).astype(np.uint8)

            img_info=image[0].numpy()
            img_info = (img_info * 255).astype(np.uint8)
            img_info = Image.fromarray(img_info).convert('RGB')

        else:
            print("Can't process batches, yet...")
            return Exception


        if lum_mask=="L WIDE":
            print('Making L mask... )')
            for b in range(batch_size):
                lut_x = [0,	127, 255]
                lut_y = [0,	127, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="L2":
            print('Making L2 mask... )')
            for b in range(batch_size):
                lut_x = [0,10, 23, 38, 56, 75, 95, 116, 138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 2, 4, 10, 21, 35, 53, 75, 99, 126, 155, 183, 210, 235, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y*lum_mask_gain, image[b].numpy(), make_info_image, lum_channel)  # out is npyarray img

        elif lum_mask=="L3":
            print('Making L3 mask... )')
            for b in range(batch_size):
                lut_x = [0,75, 95, 116, 138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 4, 10, 21, 38, 61, 95, 132, 174, 215, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="L4":
            print('Making L4 mask... )')
            for b in range(batch_size):
                lut_x = [0,138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 4, 15, 35, 68, 119, 183, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="L5":
            print('Making L5 mask... )')
            for b in range(batch_size):
                lut_x = [0,179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 4, 18, 56, 132, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="L6 NARROW":
            print('Making L6 mask... )')
            for b in range(batch_size):
                lut_x = [0,216, 224, 232, 239, 245, 250, 255]
                lut_y = [0,0, 2, 10, 29, 68, 141, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D WIDE":
            for b in range(batch_size):
                lut_x = [0, 127, 255]
                lut_y = [255, 127, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D2":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [255, 247, 237, 220, 199, 175, 148, 122, 97, 73, 51, 33, 18, 6, 2, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D3":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 159, 179, 198, 254,255]
                lut_y = [255, 239, 220, 189, 155, 120, 86, 58, 37, 21, 8, 2, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D4":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 170,255]
                lut_y = [255, 224, 189, 141, 95, 57, 29, 12, 4, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D5":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 120,255]
                lut_y = [255, 198, 141, 77, 35, 12, 2, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="D6 NARROW":
            for b in range(batch_size):
                lut_x = [0, 4, 10, 16, 23, 30, 38, 47, 56, 138,139,255]
                lut_y = [255, 208, 153, 113, 77, 45, 23, 10, 4, 0,0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="(A) DARK":
            for b in range(batch_size):
                lut_x = [0, 35, 100]
                lut_y = [255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="(B) MID-DARK":
            for b in range(batch_size):
                lut_x = [0, 29, 64, 99, 164]
                lut_y = [104, 190, 255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="(C) CENTER":
            for b in range(batch_size):
                lut_x = [28, 93, 128, 163,228 ]
                lut_y = [0, 190, 255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image, lum_channel)  # out is npyarray img

        elif lum_mask=="(D) MID-LIGHT":
            for b in range(batch_size):
                lut_x = [0, 91, 156, 191, 226, 255]
                lut_y = [0, 0,  190,  255, 190, 101]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image, lum_channel)  # out is npyarray img

        elif lum_mask=="(E) LIGHT":
            for b in range(batch_size):
                lut_x = [0,155, 220, 255]
                lut_y = [0, 0, 190, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

# STRICT MAKS = STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =
        elif lum_mask=="[0] STRICT DARK":
            for b in range(batch_size):
                lut_x = [0, 20,70]
                lut_y = [255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[1] STRICT":
            for b in range(batch_size):
                lut_x = [0,   6, 26, 46, 96]
                lut_y = [167,190,255,190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[2] STRICT":
            for b in range(batch_size):
                lut_x = [0, 31, 51,  71, 121]
                lut_y = [72,190,255,190,  0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[3] STRICT":
            for b in range(batch_size):
                lut_x = [7,57,77,97,147]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[4] STRICT":
            for b in range(batch_size):
                lut_x = [32,82,102,122,172]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[5] STRICT CENTER":
            for b in range(batch_size):
                lut_x = [58,108,128,148,198]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[6] STRICT":
            for b in range(batch_size):
                lut_x = [83,133,153,173,223]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img


        elif lum_mask=="[7] STRICT":
            for b in range(batch_size):
                lut_x = [109,159,179,199,249]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[8] STRICT":
            for b in range(batch_size):
                lut_x = [134,184,204,224,255]
                lut_y = [0,190,255,190,72]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[9] STRICT":
            for b in range(batch_size):
                lut_x = [160,210,230,250,255]
                lut_y = [0,190,255,190,72]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="[10] STRICT LIGHT":
             for b in range(batch_size):
                lut_x = [185, 235,255]
                lut_x = np.array(lut_x)
                lut_y = [0,190,255]
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="M":
            lut_y=make_step(10)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info=info_image(lut_x, lut_y*lum_mask_gain, image[b].numpy(), make_info_image,lum_channel) #out is npyarray img

        elif lum_mask=="M2":
            lut_y=make_step(50)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="M3":
            lut_y=make_step(100)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="M4":
            lut_y=make_step(150)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

        elif lum_mask=="M5 WIDE":
            lut_y=make_step(200)
            lut_y = np.array(lut_y)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img

#         elif lum_mask=="M2":
#             for b in range(batch_size):
#                 lut_x = [0,10,23,38,56,75,95,116,159,179,198,216,232,245,255]
#                 lut_y = [0,27,51,86,112,157,188,209,220,206,179,144,102,56,0]
#                 out_img=apply_curve(lut_x, lut_y, image[b].numpy(), lum_channel)
#
# #                result[b] = torch.tensor(np.array(out_img.convert('RGB')) / 255.0 )
# #                result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.0 )
#         elif lum_mask=="M3":
#             for b in range(batch_size):
#                 lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 159, 179, 198, 216, 232, 245, 255]
#                 lut_y = [0, 34, 64, 102, 140, 174, 202, 220, 229, 219, 195, 162, 120, 68, 0]
#                 out_img=apply_curve(lut_x, lut_y, image[b].numpy(), lum_channel)
#
# #                result[b] = torch.tensor(np.array(out_img.convert('RGB')) / 255.0 )
# #                result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.0 )
#         elif lum_mask=="M4":
#             for b in range(batch_size):
#                 lut_x = [0,10,23,38,56,75,95,116,159,179,198,216,232,245,255]
#                 lut_y = [0,57,102,154,195,224,242,250,253,249,238,216,175,109,0]
#                 out_img=apply_curve(lut_x, lut_y, image[b].numpy(), lum_channel)
# #                result[b] = torch.tensor(np.array(out_img.convert('RGB')) / 255.0 )
# #                result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.0 )
#
#         elif lum_mask=="M5":
#             for b in range(batch_size):
#                 lut_x = [0, 10, 23, 38, 56, 75, 95, 179, 198, 216, 232, 245, 255]
#                 lut_y = [0, 92, 154, 210, 238, 250, 254, 255, 253, 248, 225, 162, 0]
#                 out_img=apply_curve(lut_x, lut_y, image[b].numpy(), lum_channel)
# #                result[b] = torch.tensor(np.array(out_img.convert('RGB')) / 255.0 )
# #                result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.
#
#         elif lum_mask=="M6 WIDE":
#             for b in range(batch_size):
#                 lut_x = [0,4,10,16,23,30,38,47,56,216,224,232,239,245,250,255]
#                 lut_y = [0,79,142,180,210,233,245,251,253,255,254,251,242,216,154,0]
#                 out_img=apply_curve(lut_x, lut_y, image[b].numpy(), lum_channel)
#
# #                result[b] = torch.tensor(np.array(out_img.convert('RGB')) / 255.0 )
# #                result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.
        elif lum_mask=="SATURATION":
            print('Making Saturation mask...')    
            for b in range(batch_size):
                tensor_img = image[b].numpy() 
                
                tensor_img = (tensor_img * 255).astype(np.uint8)       
                pil_im = Image.fromarray(tensor_img).convert('L')
#                pil_im_inv=ImageOps.invert(pil_im)
                
                im_bgr = cv2.cvtColor(tensor_img, cv2.COLOR_RGB2BGR)
                img_hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)

                saturation = img_hsv[:, :, 1]
                                               
                out_img=np.array(saturation)                
                print('out_img', type(out_img),out_img.size, out_img.min,out_img.max)
                print('saturation', type(saturation), saturation.size)

                #out_img=Image.fromarray(out_img).convert('RGB')
                out_img = Image.fromarray(out_img).convert('L')

        elif lum_mask=="SATURATION_INVERT": 
            print('Making inverted Saturation mask...')    
            for b in range(batch_size):
                tensor_img = image[b].numpy() 
                
                tensor_img = (tensor_img * 255).astype(np.uint8)       
#                pil_im = Image.fromarray(tensor_img).convert('L')
                
                im_bgr = cv2.cvtColor(tensor_img, cv2.COLOR_RGB2BGR)
                img_hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)

                saturation = img_hsv[:, :, 1]
                                               
                out_img=np.array(saturation)                
                print('out_img', type(out_img),out_img.size, out_img.min,out_img.max)
                print('saturation', type(saturation), saturation.size)

                #out_img=Image.fromarray(out_img).convert('RGB')
                out_img = Image.fromarray(out_img).convert('L')
                out_img=ImageOps.invert(out_img)

        elif lum_mask=="WHITE":
            print('Making WHITE mask...')
            out_img = Image.new('L', (width, height), int(255* lum_mask_gain))
            lut_x = np.array([0, 127, 255])
            lut_x = np.array(lut_x)
            lut_y = np.array([255, 255, 255])
            lut_y = np.array(lut_y)
            for b in range(batch_size):
                img_info = info_image(lut_x, lut_y, image[b].numpy(), make_info_image, lum_channel)

#                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image,lum_channel)  # out is npyarray img


        else:        
            
            return (image, )
        

        # #PIL.ImageOps.equalize(image, mask=None)
        # if lum_maskEQ=="yes":
        #     print('Making mask Equalization...')
        #     out_img=ImageOps.equalize(out_img, mask=None )

        if lum_mask_smooth>0:
            print('Making mask Blur...')
            out_img = out_img.filter(ImageFilter.GaussianBlur(lum_mask_smooth))

            out_img = np.asarray(out_img)
            # Convert from integers to floats
            out_img = out_img.astype('float32')
            #out_img=np.clip(out_img, 0, 255).astype(np.uint8)
            out_img = out_img/np.max(out_img) * 255
            #out_img = out_img.astype(np.uint8)
            #out_img=Image.fromarray(out_img)

        # gamma

#        out_img = np.array(out_img).astype(np.float32)
#        out_img = np.clip(np.power(out_img, lum_mask_gamma), 0, 1)
#        out_img = out_img.astype(np.uint8)
#        out_img = Image.fromarray(out_img)
        
        # out_img_rgb=out_img.convert('RGB')
        # LUT = ImageFilter.Color3DLUT.generate((11,11,11), lambda r, g, b: (r**lum_mask_gamma, g**lum_mask_gamma, b**lum_mask_gamma))
        # out_img = out_img_rgb.filter(LUT).convert('L')
                    
        #convert FROM PILLOW  
                  
        # to tensor mask
        result_mask_one= torch.tensor(np.array(out_img).astype(np.uint8) / 255.0 )

        #to tensor image

        img_info= np.array(img_info.convert('RGB'))
        img_info = img_info / 255
        img_info = torch.from_numpy(img_info).unsqueeze(0)
        #out_img = заменить на info image


        return(image, result_mask_one, img_info,)

def fig2img(fig):
    """Convert a Matplotlib figure to a PIL Image and return it"""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, bbox_inches='tight', dpi=(250))
    buf.seek(0)
    img = Image.open(buf)
    return img

def draw_one_curve(x, y, im, lum_channel): #im in PILlow format
    print('Making image with curve')
    x, y = interp256(x, y)

    x = np.array(x)
    y = np.array(y)
######
    image_np = np.array(im)
    r, g, b = image_np[:, :, 0], image_np[:, :, 1], image_np[:, :, 2]
    out = []
    if lum_channel=='ALL':
        hist = im.convert('L').histogram()

    elif lum_channel == 'R':
        hist = im.getchannel(0).histogram()
    elif lum_channel == 'G':
        hist = im.getchannel(1).histogram()
    elif lum_channel == 'B':
        hist = im.getchannel(2).histogram()
    elif lum_channel == 'Magenta':
        #channels=split_6_colors(image_np)
        img_cmyk = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        # c, m, y = im.split()
        hist = img_cmyk.getchannel(1).histogram()
    elif lum_channel == 'Cyan':
        #channels=split_6_colors(image_np)
        img_cmyk = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        # c, m, y = im.split()
        hist = img_cmyk.getchannel(0).histogram()
    elif lum_channel == 'Yellow':
        #channels=split_6_colors(image_np)
        img_cmyk = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        # c, m, y = im.split()
        hist = img_cmyk.getchannel(2).histogram()

    elif lum_channel == 'Skin_tone':
        #channels=split_6_colors(image_np)
        #img_cmyk = im.convert("CMYK")  # Convert to CMYK if not already
        skin_mask=make_skin_mask(np.array(im))
        skin_mask=Image.fromarray(skin_mask)
        # Split into CMYK
        # c, m, y = im.split()
        hist = skin_mask.convert('L').histogram()
        hist[0]=0

    else:
        print('Unknown image channel, must be: ALL, R, G, B, Magenta, Cyan, Yellow, Skin_tone')
        return Exception

    hist = (np.array(hist) / np.max(np.array(hist)))
    #hist=np.array(hist)
    hist = hist * 255
    print(f'Histogram max: {np.max(hist)}')
########################

    fig = plt.figure()
    fig.patch.set_facecolor((.5, .5, .5))
    ax = fig.add_subplot()
#    f, ax = plt.subplots(1)
    ax.set_facecolor((.5, .5, .5))

    #plot histogram
    plt.plot(hist, color='black', alpha=1.0)
    #plt.fill(hist, color=(.2, .2, .2), alpha=0.3)
    if lum_channel=='ALL':
        plt.fill_between(x, hist, color=(.2, .2, .2), alpha=0.3)
    elif lum_channel=='R':
        plt.fill_between(x, hist, color=(.7, 0, 0), alpha=0.3)
    elif lum_channel=='G':
        plt.fill_between(x, hist, color=(0, .7, 0), alpha=0.3)
    elif lum_channel=='B':
        plt.fill_between(x, hist, color=(0, 0, .7), alpha=0.3)
    elif lum_channel=='Magenta':
        plt.fill_between(x, hist, color=(.7, 0, .7), alpha=0.3)
    elif lum_channel=='Cyan':
        plt.fill_between(x, hist, color=(0, .7, .7), alpha=0.3)
    elif lum_channel=='Yellow':
        plt.fill_between(x, hist, color=(.7, .7, 0), alpha=0.3)
    elif lum_channel=='Skin_tone':
        plt.fill_between(x, hist, color=(255/255, 219/255, 172/255), alpha=0.3) #(255, 219, 172)


    plt.plot(x, y, marker='o', color=(1,1,1), markerfacecolor=(.1,.1,.1), markersize=3, linewidth=2, markeredgewidth=.5)
    plt.grid()
    ax.set_aspect('equal', adjustable='box')

    yt = ax.get_yticks()
    yt = []
    yt = np.append(yt, [0, 63, 127, 195, 255])
    ax.set_yticks(yt)
    # ax.set_yticklabels(np.round(yt,1))
    ax.set_yticklabels(yt.astype(int))

    ax.set_xticks(yt)
    ax.set_xticklabels(yt.astype(int))

    plt.xlim(0, 255)
    plt.ylim(0, 255)
    #plt.show()
    #plt.savefig('curve.png', bbox_inches='tight', dpi=(250))
    img = fig2img(fig)
    plt.close()
    return img

def make_step(width): #make normalized curve with smoothedges
    x2 = np.linspace(0, 255, 256)
    x2 = x2.astype(int)

    if width>len(x2):
        wigth=len(x2)
    width=int(width)
    xstart=len(x2)/2
    xstart=int(xstart)
    #y2=x2
    y2=[1]*len(x2)
    d1=int(xstart-width/2)
    d2=int(xstart+width/2)
    #y2[:]=1
    #tw=turkey_window(d1*2,1)
    #tw=signal.windows.gaussian(d1*2+1, 30)
    #tw=signal.windows.tukey(d1*2+1, 1)
    tw=signal.windows.blackmanharris(d1*2+1)
    for step in range(0,d1,1):
       y2[step]=tw[step]

    tw_step = d1
    for step in range(d2,len(x2),1):
        y2[step]=tw[tw_step]
        tw_step=tw_step+1

    #more smoothing for curve
    y2 = signal.savgol_filter(y2, 20, 1),  # order of fitted polynomial
    y2 = np.squeeze(y2)

    y2 = y2 - np.min(y2)
    y2 = y2 / np.max(y2)
    y2 = y2 * 255
    y2 = y2.astype(int)

    #print(f'xstart: {xstart}')
    #print(f'y2: {y2}')
    #smoothed_step=smoothstep(y2, 0, 1, 1)
    #smoothed_step = smoothclamp(y2, 50, 128)
    #smoothed_step =math.erf(y2)
    #smoothclamp
    #print(f'smoothed_step: {y2}')
    return y2

def info_image(x, y, im, make_info_image, lum_channel):

    im = (im * 255).astype(np.uint8)
    im=Image.fromarray(im).convert('RGB')  # now its in PIL format

    if make_info_image=="yes":
        im=draw_one_curve(x, y, im, lum_channel)
        return im
    else:
        return im

def interp256(lut_x, lut_y):
    if len(lut_x) <256:
        #make interpolation
        x_interp = np.linspace(0, 255, 256)
        # ‘linear’, ‘nearest’, ‘nearest - up’, ‘zero’, ‘slinear’, ‘quadratic’, ‘cubic’, ‘previous’, or ‘next’.‘zero’, ‘slinear’, ‘quadratic’ and ‘cubic’
        f = interp1d(lut_x, lut_y, kind='quadratic', fill_value="extrapolate")  # Use cubic interpolation

        y_interp = f(x_interp)
        # intfunc = spi.interp1d(x_interp,y_data,fill_value="extrapolate")
        # y_interp = intfunc(x_new)
        y_interp[y_interp < 0] = 0
        y_interp[y_interp > 255] = 255
        lut_x = x_interp
        lut_y = y_interp
        return x_interp, y_interp
    return lut_x, lut_y

def apply_curve(lut_x, lut_y, tensor_img, lum_channel):
#    if not lum_channel =="ALL":
#        print('NOW only can process ALL channels')
#        return Exception

    tensor_img = (tensor_img * 255).astype(np.uint8)

    im=Image.fromarray(tensor_img).convert('RGB')

    lut_x, lut_y=interp256(lut_x, lut_y)

    lut_u8 = np.interp(np.arange(0, 256), lut_x, lut_y).astype(np.uint8)        
                                                                                
    R, G, B, A = [0, 1, 2, 3]                                                   
    source = im.split()



    print(f'im size: {im.size}')
    print(f'im bands: {im.getbands()}')
    out = []
    out2=[]
    if lum_channel=='ALL':
        for band in [R, G, B]:
            out.append(source[band].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='R':
        for band in [R, G, B]:
            out.append(source[0].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='G':
        for band in [R, G, B]:
            out.append(source[1].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='B':
        for band in [R, G, B]:
            out.append(source[2].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='Cyan':
        img = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        #c, m, y = im.split()
        source = im.split()
        for band in [R, G, B]:
            out.append(source[0].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='Magenta':
        img = im.convert("CMYK")  # Convert to CMYK if not already

        # Split into CMYK
        #c, m, y = im.split()
        source = im.split()

        for band in [R, G, B]:
            out.append(source[1].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel == 'Yellow':
        img = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        # c, m, y = im.split()
        source = im.split()
        for band in [R, G, B]:
            out.append(source[2].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel == 'Skin_tone':
        #img = im.convert("CMYK")  # Convert to CMYK if not already
        # Split into CMYK
        # c, m, y = im.split()
        skin_mask=make_skin_mask(np.array(im))
        #print(f'Skin_mask min/max: {np.min(skin_mask)}/{np.max(skin_mask)}, dim: {skin_mask.ndim}, shape: {skin_mask.shape}')
        skin_mask=Image.fromarray(skin_mask)

        source = skin_mask.split()
        for band in [R, G, B]:
            out.append(source[0].point(lut_u8))

        #out_mask = Image.merge('RGB', skin_mask)
        out_mask = Image.merge('RGB', out)
        #out_mask = skin_mask.convert('L')

    out_mask = out_mask.convert('L')
#    print(f'mode out_mask: {out_mask.mode}')
#    print(f'mode out_mask: {out_mask.info}')
#    print(f'mode out_mask: {out_mask.getbands(), type(out_mask)}')
    #print(f'Size of out_mask: {out_mask.shape}')
    #return MASK
    return out_mask


class LumColorCorrect:
    def __init__(self):
        self.NODE_NAME="Luminocity Mask Color Correct"
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                #"mask": ("MASK",),

                "auto_wb": (["on", "off"], {"default": "off"
                }),

                "temperature": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 5
                }),

                "hue": ("FLOAT", {
                    "default": 0,
                    "min": -180,
                    "max": 180,
                    "step": 1
                }),
                # "brightness_lab": ("FLOAT", {
                #     "default": 0,
                #     "min": -100,
                #     "max": 100,
                #     "step": 5
                # }),
                # "contrast_lab": ("FLOAT", {
                #     "default": 0,
                #     "min": -100,
                #     "max": 100,
                #     "step": 5
                # }),
                "saturation_lab": ("FLOAT", {
                    "default": 1,
                    "min": 0,
                    "max": 5,
                    "step": 0.01
                }),
                "saturation_rgb": ("FLOAT", {
                    "default": 1,
                    "min": 0,
                    "max": 5,
                    "step": 0.01
                }),
                "levels_black_point": ("FLOAT", {
                    "default": 0,
                    "min": 0,
                    "max": 255,
                    "step": 1
                }),
                "levels_mid_point": ("FLOAT", {
                    "default": 1,
                    "min": 0.05,
                    "max": 9.9,
                    "step": 0.01
                }),
                "levels_white_point": ("FLOAT", {
                    "default": 255,
                    "min": 0,
                    "max": 255,
                    "step": 1
                }),
                "contrast_clahe_onoff": (["on", "off"], {"default": "off"}),

                "contrast_clahe_clip_LAB": ("FLOAT", {
                    "default": 2,
                    "min": 1,
                    "max": 4,
                    "step": 0.01
                }),
                "contrast_clahe_tile_LAB": ("INT", {
                    "default": 8,
                    "min": 1,
                    "max": 50,
                    "step": 1
                }),

                "unsharp_mask_onoff": (["on", "off"], {"default": "off"}),

                "unsharp_mask_sigma_LAB": ("FLOAT", {
                    "default": 1,
                    "min": 1,
                    "max": 10,
                    "step": 0.01
                }),
                "unsharp_mask_strength_LAB": ("FLOAT", {
                    "default": 1.5,
                    "min": 1,
                    "max": 5,
                    "step": 0.01
                }),
                "blue_ch_overlay_contrast": ("FLOAT", {
                    "default": 0,
                    "min": -1,
                    "max": +1,
                    "step": 0.01
                }),

                # "gamma": ("FLOAT", {
                #     "default": 1,
                #     "min": 0.2,
                #     "max": 2.2,
                #     "step": 0.1
                # }),
                
                #===================================================
                "sharpen_factor": ("FLOAT", {
                    "default": 0,
                    "min": 0,
                    "max": 30,
                    "step": 0.2,
                }),
                "blue_primary_saturation": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 1,
                }),
                "vignette_amount": ("FLOAT", {
                    "default": 0, "min": -1, "max": 1, "step": 0.01,
                    "tooltip": "Negative values darken the edges; positive values lighten them. Zero disables the vignette.",
                }),
                "vignette_size": ("FLOAT", {
                    "default": 0.35, "min": 0, "max": 1, "step": 0.01,
                    "tooltip": "Size of the unaffected center, relative to the distance to the corners.",
                }),
                "vignette_smoothing": ("FLOAT", {
                    "default": 0.5, "min": 0, "max": 1, "step": 0.01,
                    "tooltip": "Width of the smooth transition from the center to the edges. Zero gives a hard edge.",
                }),
                "contrast": ("FLOAT", {
                    "default": 1, "min": 0, "max": 3, "step": 0.01,
                    "tooltip": "Image contrast: 1 leaves it unchanged. The input mask controls where it is applied.",
                }),
                "brightness": ("FLOAT", {
                    "default": 1, "min": 0, "max": 3, "step": 0.01,
                    "tooltip": "Image brightness after contrast: 1 leaves it unchanged. The input mask controls where it is applied.",
                }),
            },
            "optional": {
                "mask": ("MASK",),  #
            }
        }

    RETURN_TYPES = ("IMAGE","MASK")
    FUNCTION = "lum_color_correct"
    CATEGORY = "MaelstromTools"

    DESCRIPTION = """Color-correct the image, optionally restricted by a mask. Contrast and brightness use the same scale as LayerStyle Brightness & Contrast: 1 is unchanged. Brightness is applied after contrast. Vignette amount darkens the edges when negative and lightens them when positive; zero disables it. Vignette size controls the unaffected center and smoothing controls the transition width. All adjustments respect the input mask."""

    @staticmethod
    def vignette_weights(height, width, size, smoothing):
        x = np.linspace(-1, 1, width, dtype=np.float32) if width > 1 else np.zeros(1, dtype=np.float32)
        y = np.linspace(-1, 1, height, dtype=np.float32) if height > 1 else np.zeros(1, dtype=np.float32)
        distance = np.sqrt((x[None, :] ** 2 + y[:, None] ** 2) * 0.5)
        if smoothing <= 0:
            return (distance > size).astype(np.float32)[..., None]
        t = np.clip((distance - size) / smoothing, 0, 1)
        return (t * t * (3 - 2 * t))[..., None]

    @staticmethod
    def apply_vignette(image, weights, amount):
        pixels = np.asarray(image, dtype=np.float32)
        strength = weights * abs(amount)
        if amount < 0:
            pixels = pixels * (1 - strength)
        else:
            pixels = pixels + (255 - pixels) * strength
        return np.clip(pixels, 0, 255).astype(np.uint8)

    @staticmethod
    def adjust_blue_primary_saturation(image_np, saturation):
        # saturation is from -100 to 100.
        # factor = 1.0 means no change.
        factor = 1.0 + saturation / 100.0

        # Convert RGB to LAB
        lab_image = cv2.cvtColor(image_np.astype(np.uint8), cv2.COLOR_RGB2LAB)

        l_channel, a_channel, b_channel = cv2.split(lab_image)

        # Scale the b* channel. Need to work with floats for multiplication.
        b_channel = b_channel.astype(np.float32)

        # The b* channel range is nominally [-128, 127] but stored in [0, 255] as uint8.
        # The center is 128.
        b_channel = (b_channel - 128) * factor + 128

        # Clip to valid range [0, 255]
        b_channel = np.clip(b_channel, 0, 255)

        # Merge channels
        merged_lab = cv2.merge([l_channel, a_channel, b_channel.astype(np.uint8)])

        # Convert back to RGB
        rgb_image = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)

        return rgb_image

    @staticmethod
    def adjust_temperature(image_np: np.ndarray, temperature: float) -> np.ndarray:
        """
        Adjusts the color temperature of an image.

        Args:
            image_np (np.ndarray): The input image as an RGB NumPy array (dtype=uint8).
                                   Note: OpenCV's imread loads images in BGR format by default.
            temperature (float): A value from -100 (cold) to 100 (warm).
                                 A value of 0 returns the original image.

        Returns:
            np.ndarray: The temperature-adjusted image as an RGB NumPy array.
        """
        if not -100 <= temperature <= 100:
            raise ValueError("Temperature must be between -100 and 100.")

        if temperature == 0:
            return image_np.copy()
        print(f'temp: ', temperature)
        # Create a look-up table (LUT) for each channel based on temperature
        x_axis = np.arange(0, 256)

        # Define the key points for the curve.
        curve_points = np.array([0, 64, 128, 192, 255])

        # The delta is how much we shift the mid-tones, scaled by the temperature.
        delta = temperature * 0.7

        if temperature > 0:  # Add warmth (increase red, decrease blue)
            # Create a monotonic increasing curve for the red channel
            red_values = np.array([0, 64 + delta * 0.5, 128 + delta, 192 + delta * 0.5, 255])
            # Create a monotonic decreasing curve for the blue channel
            blue_values = np.array([0, 64 - delta * 0.5, 128 - delta, 192 - delta * 0.5, 255])
        else:  # Add coldness (increase blue, decrease red)
            delta = abs(delta)
            # Create a monotonic decreasing curve for the red channel
            red_values = np.array([0, 64 - delta * 0.5, 128 - delta, 192 - delta * 0.5, 255])
            # Create a monotonic increasing curve for the blue channel
            blue_values = np.array([0, 64 + delta * 0.5, 128 + delta, 192 + delta * 0.5, 255])

        # Use interpolation to create the full 256-value LUTs
        red_lut = np.interp(x_axis, curve_points, red_values).clip(0, 255).astype(np.uint8)
        blue_lut = np.interp(x_axis, curve_points, blue_values).clip(0, 255).astype(np.uint8)

        # Apply the LUTs to the respective channels using NumPy indexing for efficiency
        adjusted_image = image_np.copy()
        # Assuming RGB channel order: Red is at index 0, Blue is at index 2
        adjusted_image[:, :, 0] = cv2.LUT(adjusted_image[:, :, 0], red_lut)
        adjusted_image[:, :, 2] = cv2.LUT(adjusted_image[:, :, 2], blue_lut)

        return adjusted_image

    #@staticmethod
    def lum_color_correct(self, image: torch.Tensor, temperature: float, hue: float,
                    #      brightness_lab: float, contrast_lab: float,
                          saturation_lab: float, saturation_rgb: float, sharpen_factor: float,
                          contrast_clahe_onoff,
                          contrast_clahe_clip_LAB: float, contrast_clahe_tile_LAB: float,
                          levels_black_point: int, levels_mid_point: float, levels_white_point: int,
                          unsharp_mask_sigma_LAB: float, unsharp_mask_strength_LAB: float, auto_wb,
                          unsharp_mask_onoff, blue_ch_overlay_contrast: float, blue_primary_saturation: float, mask: torch.Tensor = None,
                          vignette_amount: float = 0, vignette_size: float = 0.35, vignette_smoothing: float = 0.5,
                          contrast: float = 1, brightness: float = 1):
        #print(f'Pillow version: {PIL.PILLOW_VERSION}')
        batch_size, height, width, _ = image.shape
        result = torch.zeros_like(image)
        vignette = self.vignette_weights(height, width, vignette_size, vignette_smoothing) if vignette_amount else None
        mask_array = mask.detach().cpu().numpy() if mask is not None else None
        if mask_array is not None and mask_array.ndim not in (2, 3):
            raise ValueError("Mask must have shape [height, width] or [batch, height, width].")


        #brightness=brightness_lab
        #brightness /= 100
        #contrast=contrast_lab
        #contrast /= 100
        #saturation_lab /= 100
        #temperature /= 100

        #brightness = 1 + brightness
        #contrast = 1 + contrast
        #saturation = 1 + saturation
        if mask is None:
            print('Mask Is None')


        for b in range(batch_size):

            tensor_image = image[b].numpy()
#            mask=mask.numpy()
            #mask=Image.fromarray((mask * 255).astype(np.uint8)).convert('L')
#            mask=Image.fromarray((mask * 255).astype(np.uint8))

            #if mask is None:
            if mask is None:
                #mask = mask.numpy()
                #mask = torch.ones_like(tensor_image)
                image_mask = Image.new('L', (width, height), 255)
                #mask = mask.numpy()
                #mask = torch.ones_like(mask)
            else:
                current_mask = mask_array[min(b, len(mask_array) - 1)] if mask_array.ndim == 3 else mask_array
                image_mask = Image.fromarray((np.clip(current_mask, 0, 1) * 255).astype(np.uint8))
                if image_mask.size != (width, height):
                    image_mask = image_mask.resize((width, height), Image.Resampling.BILINEAR)


            modified_image = Image.fromarray((tensor_image * 255).astype(np.uint8))
            #modified_image_01 = Image.fromarray((tensor_image).astype(np.uint8))
            image_start=modified_image
            
            # brightness
            #image_lab = modified_image.convert('RGB', 'LAB')
            image_lab = modified_image.convert('LAB')

            image_np = np.array(image_lab)

            im1_pil=image_start

            print('processing lab levels')
            #out_pil_image=adjust_lab_levels(np.array(image_start), 0, .3, 255)
            out_pil_image=image_start

            if  auto_wb=='on':
                out_pil_image = automatic_white_balance(np.array(out_pil_image))

            if temperature !=0:
                print(f'Adjusting temperature')
                out_pil_image=self.adjust_temperature(np.array(out_pil_image), temperature)

            if saturation_lab != 1:
                print(f'Saturation LAB={saturation_lab}')
                out_pil_image = adjust_saturation_lab(np.array(out_pil_image), saturation_lab)

            if saturation_rgb != 1:
                print(f'Saturation RGB={saturation_rgb}')
                out_pil_image = Image.fromarray(np.array(out_pil_image))
                out_pil_image = ImageEnhance.Color(out_pil_image).enhance(saturation_rgb)
                out_pil_image = np.array(out_pil_image)

            #out_pil_image = adjust_saturation_lab2(np.array(out_pil_image), saturation_lab)

            if levels_mid_point != 1:
                out_pil_image=photoshop_like_lab_adjustment(np.array(out_pil_image), levels_black_point, levels_mid_point, levels_white_point, output_white=255, output_black=0)

            if contrast_clahe_onoff=='on':
                out_pil_image=lab_clahe_contrast(np.array(out_pil_image), contrast_clahe_clip_LAB, contrast_clahe_tile_LAB)

            if unsharp_mask_onoff=='on':
                out_pil_image=unsharp_mask_lab(np.array(out_pil_image), unsharp_mask_sigma_LAB, unsharp_mask_strength_LAB)

            if blue_ch_overlay_contrast !=0:
                out_pil_image=make_blue_ch_overlay_contrast(np.array(out_pil_image), blue_ch_overlay_contrast)

            out_pil_image = adjust_hue(np.array(out_pil_image), hue)

            #out_pil_image=automatic_white_balance(out_pil_image)


            if blue_primary_saturation != 0:
                print(f'Adjusting blue primary saturation by {blue_primary_saturation}')
                out_pil_image = self.adjust_blue_primary_saturation(np.array(out_pil_image), blue_primary_saturation)

            if contrast != 1:
                out_pil_image = np.array(ImageEnhance.Contrast(Image.fromarray(np.asarray(out_pil_image)).convert('RGB')).enhance(contrast))

            if brightness != 1:
                out_pil_image = np.array(ImageEnhance.Brightness(Image.fromarray(np.asarray(out_pil_image)).convert('RGB')).enhance(brightness))

            if vignette is not None:
                out_pil_image = self.apply_vignette(out_pil_image, vignette, vignette_amount)

            out_pil_image = Image.composite(Image.fromarray(out_pil_image).convert('RGB'), im1_pil, image_mask)


            #convert FROM PILLOW
            
            modified_image=np.array(out_pil_image)
            modified_image = modified_image / 255
            modified_image = torch.from_numpy(modified_image).unsqueeze(0)
        

            result[b] = modified_image

        return (result, )


class BlendMasked:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "mask": ("MASK",),                
                "blend_factor": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "blend_mode": (["normal", "multiply", "screen", "overlay", "soft_light"],),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "blend_images"

    CATEGORY = "MaelstromTools"

    def blend_images(self, image1: torch.Tensor, image2: torch.Tensor, blend_factor: float, blend_mode: str, mask: torch.Tensor):
        if image1.shape != image2.shape:
            image2 = self.crop_and_resize(image2, image1.shape)

        blended_image = self.blend_mode(image1, image2, blend_mode)
        blended_image = image1 * (1 - blend_factor) + blended_image * blend_factor
        blended_image = torch.clamp(blended_image, 0, 1)
        
        # apply mask
        #from torch
        batch_size, img_h, img_w, img_c = image1.shape

        for b in range(batch_size):
            tensor_image1 = image1[b].numpy()
            image1_pil=Image.fromarray((tensor_image1 * 255).astype(np.uint8))
            
        mask=mask.numpy()
        mask_pil=Image.fromarray((mask * 255).astype(np.uint8)).convert('L')
#        mask.pil=Image.fromarray((mask * 255).astype(np.uint8))
        blended_image=blended_image[0].numpy()            
        blended_image_pil=Image.fromarray((blended_image * 255).astype(np.uint8))
        
        blended_image = Image.composite(blended_image_pil, image1_pil, mask_pil)      
        
        #convert FROM PILLOW            
            
        blended_image=np.array(blended_image)
        blended_image = blended_image / 255
        blended_image = torch.from_numpy(blended_image).unsqueeze(0)        
        
        return (blended_image,)

    def blend_mode(self, img1, img2, mode):
        if mode == "normal":
            return img2
        elif mode == "multiply":
            return img1 * img2
        elif mode == "screen":
            return 1 - (1 - img1) * (1 - img2)
        elif mode == "overlay":
            return torch.where(img1 <= 0.5, 2 * img1 * img2, 1 - 2 * (1 - img1) * (1 - img2))
        elif mode == "soft_light":
            return torch.where(img2 <= 0.5, img1 - (1 - 2 * img2) * img1 * (1 - img1), img1 + (2 * img2 - 1) * (self.g(img1) - img1))
        else:
            raise ValueError(f"Unsupported blend mode: {mode}")

    def g(self, x):
        return torch.where(x <= 0.25, ((16 * x - 12) * x + 4) * x, torch.sqrt(x))

    def crop_and_resize(self, img: torch.Tensor, target_shape: tuple):
        batch_size, img_h, img_w, img_c = img.shape
        _, target_h, target_w, _ = target_shape
        img_aspect_ratio = img_w / img_h
        target_aspect_ratio = target_w / target_h

        # Crop center of the image to the target aspect ratio
        if img_aspect_ratio > target_aspect_ratio:
            new_width = int(img_h * target_aspect_ratio)
            left = (img_w - new_width) // 2
            img = img[:, :, left:left + new_width, :]
        else:
            new_height = int(img_w / target_aspect_ratio)
            top = (img_h - new_height) // 2
            img = img[:, top:top + new_height, :, :]

        # Resize to target size
        img = img.permute(0, 3, 1, 2) # Torch wants (B, C, H, W) we use (B, H, W, C)
        img = F.interpolate(img, size=(target_h, target_w), mode='bilinear', align_corners=False)
        img = img.permute(0, 2, 3, 1)

        return img

# Tensor to PIL
def tensor2pil(image):
    return Image.fromarray(np.clip(255. * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))

# Convert PIL to Tensor
def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)
def get_mean_and_std_optimized(x):
    """Calculates and returns the flattened mean and standard deviation per channel."""
    x_mean, x_std = cv2.meanStdDev(x)
    # Flatten the arrays (shape becomes (3,))
    x_mean = x_mean.flatten()
    x_std = x_std.flatten()
    # np.around is optional here, calculations will use floats anyway
    # x_mean = np.around(x_mean, 2)
    # x_std = np.around(x_std, 2)
    return x_mean, x_std
#def sharpen(self, image: torch.Tensor, sharpen_radius: int, sigma:float, alpha: float):
class LumImageColorMatch:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "REFERENCE": ("IMAGE",),
                "TARGET": ("IMAGE",),
#                "mask": ("MASK",),
                "weight": ("FLOAT", {"default": 1, "min": 0.0, "max": 1.0, "step": 0.01}),
                # "blend_factor": ("FLOAT", {
                #     "default": 0.5,
                #     "min": 0.0,
                #     "max": 1.0,
                #     "step": 0.01
                # }),
                # "blend_mode": (["normal", "multiply", "screen", "overlay", "soft_light"],),
            },
        }    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"

    CATEGORY = "MaelstromTools"





    def color_match_images(self, source, target):
        print('Maelstrom optimised image color match')

        # Small epsilon to prevent division by zero
        EPSILON = 1e-6

        # Optimized get_mean_and_std (using flatten)

        # Optimized color_transfer using NumPy vectorization

        #source = REFERENCE
        #target = TARGET
        """
        Transfers the color characteristics of the target image to the source image
        using the LAB color space and NumPy vectorization.

        Args:
            source (PIL.Image): The source image.
            target (PIL.Image): The target image.

        Returns:
            PIL.Image: The source image with transferred colors.
        """
        # 1. Convert PIL Images to NumPy arrays (RGB uint8)
        # Ensure input is numpy array - user might pass array directly
        source_np = np.array(source)
        target_np = np.array(target)

        # Basic validation
        if source_np.ndim != 3 or source_np.shape[-1] != 3:
            raise ValueError("Source image must be a 3-channel image.")
        if target_np.ndim != 3 or target_np.shape[-1] != 3:
            raise ValueError("Target image must be a 3-channel image.")
        if source_np.dtype != np.uint8:
            warnings.warn(f"Source image dtype is {source_np.dtype}, converting to uint8.", UserWarning)
            source_np = source_np.astype(np.uint8)
        if target_np.dtype != np.uint8:
            warnings.warn(f"Target image dtype is {target_np.dtype}, converting to uint8.", UserWarning)
            target_np = target_np.astype(np.uint8)

        # 2. Convert RGB to LAB color space
        # OpenCV expects BGR by default for reading/writing, but RGB for conversions
        # Assuming input PIL images are RGB. cvtColor handles RGB<->LAB correctly.
        source_lab = cv2.cvtColor(source_np, cv2.COLOR_RGB2LAB)
        target_lab = cv2.cvtColor(target_np, cv2.COLOR_RGB2LAB)
        #print(f'Length source lab: {len(source_lab)}')
        # 3. Calculate means and standard deviations for LAB channels
        s_mean, s_std = get_mean_and_std_optimized(source_lab)
        t_mean, t_std = get_mean_and_std_optimized(target_lab)

        # 4. Perform the color transfer using vectorized operations

        # --- Prepare for calculation ---
        # Convert source LAB to float32 for calculations to prevent data type issues
        source_lab_float = source_lab.astype(np.float32)

        # Add epsilon to source std deviation to avoid division by zero
        s_std_safe = np.maximum(s_std, EPSILON)  # Use maximum to avoid changing non-zero stds significantly
        if np.any(s_std <= EPSILON):
            warnings.warn(
                "Source image has zero or near-zero standard deviation in one or more channels. Results may be unstable.",
                RuntimeWarning)

        # --- Apply the core formula using broadcasting ---
        # Subtract source mean (broadcasts mean across image dimensions)
        transformed_lab = source_lab_float - s_mean
        # Scale by standard deviation ratio (broadcasts ratio)
        transformed_lab *= (t_std / s_std_safe)
        # Add target mean (broadcasts mean)
        transformed_lab += t_mean

        # 5. Clip the values to the valid range [0, 255]
        # Note: While LAB channels have different theoretical ranges (L: 0-100),
        # OpenCV's uint8 representation typically maps them to 0-255.
        # Clipping ensures values are valid for uint8 conversion.
        transformed_lab_clipped = np.clip(transformed_lab, 0, 255)

        # 6. Round to nearest integer (mimics original `round()`) and convert back to uint8
        transformed_lab_uint8 = np.round(transformed_lab_clipped).astype(np.uint8)

        # 7. Convert LAB back to RGB color space
        result_rgb = cv2.cvtColor(transformed_lab_uint8, cv2.COLOR_LAB2RGB)

        # 8. Convert NumPy array back to PIL Image
        result_pil = Image.fromarray(result_rgb)

        return result_pil

    def run(self, REFERENCE, TARGET, weight):
        res = []
        source=REFERENCE
        target=TARGET

        # batch-list
        source_list = [source[i:i + 1, ...] for i in range(source.shape[0])]
        target_list = [target[i:i + 1, ...] for i in range(target.shape[0])]

        # 长度纠正为相等
        if len(target_list) != len(source_list):
            target_list = target_list * (len(source_list) // len(target_list)) + target_list[
                                                                                 :len(source_list) % len(target_list)]

        for i in range(len(source_list)):
            target = target_list[i]
            source = source_list[i]

            target = tensor2pil(target)
            image = tensor2pil(source)

            image_res = self.color_match_images(image, target)

            # weight Blend image # contributors:@ning
            blend_mask = Image.new(mode="L", size=image.size,
                                   color=(round(weight * 255)))
            blend_mask = ImageOps.invert(blend_mask)
            img_result = Image.composite(image, image_res, blend_mask)
            del image, image_res, blend_mask

            img_result = pil2tensor(img_result)

            res.append(img_result)

        # list - batch
        res = torch.cat(res, dim=0)

        return (res,)

    
# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "Example": Sqresize,
    "LumMasks": LumMasks,    
    "LumColorCorrect": LumColorCorrect,    
    "BlendMasked": BlendMasked,        
    "LumImageColorMatch":LumImageColorMatch,
}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "Example": "Resize to Square with fill",
    "LumMasks": "LuminocityMaskCreate",
    "LumColorCorrect": "LumMaskColorCorrect",        
    "BlendMasked": "LumBlendImages",    
    "LumImageColorMatch": "LumImageColorMatch",    
 
}

