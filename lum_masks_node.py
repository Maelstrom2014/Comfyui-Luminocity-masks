# splines
# https://me.jonathanlurie.fr/canvasSpliner/examples/
# https://github.com/jonathanlurie/canvasSpliner?tab=readme-ov-file
import cv2 as cv
import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter, ImageOps, ImageChops
import os
from scipy import signal
from scipy.special import comb
import matplotlib.pyplot as plt
import math
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import scipy.interpolate as spi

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
                "lum_channel": (["ALL","R", "G", "B"],{"default": "ALL"}), 
                "lum_mask": (["(A) DARK", "(B) MID-DARK", "(C) CENTER","(D) MID-LIGHT", "(E) LIGHT",
                "[0] STRICT DARK","[1] STRICT","[2] STRICT","[3] STRICT","[4] STRICT","[5] STRICT CENTER","[6] STRICT","[7] STRICT","[8] STRICT","[9] STRICT","[10] STRICT LIGHT",
                "L WIDE", "L2","L3","L4", "L5", "L6 NARROW", "M","M2", "M3","M4","M5 WIDE",
                'D WIDE', 'D2','D3','D4', 'D5', 'D6 NARROW',
                "SATURATION", "SATURATION_INVERT"],{"default": "(C) CENTER"}),

                "lum_mask_gain": ("FLOAT", {"default": 1, "min": 0, "max": 1}),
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
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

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
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="L4":
            print('Making L4 mask... )')
            for b in range(batch_size):
                lut_x = [0,138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 4, 15, 35, 68, 119, 183, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="L5":
            print('Making L5 mask... )')
            for b in range(batch_size):
                lut_x = [0,179, 198, 216, 232, 245, 255]
                lut_y = [0,0, 4, 18, 56, 132, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="L6 NARROW":
            print('Making L6 mask... )')
            for b in range(batch_size):
                lut_x = [0,216, 224, 232, 239, 245, 250, 255]
                lut_y = [0,0, 2, 10, 29, 68, 141, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D WIDE":
            for b in range(batch_size):
                lut_x = [0, 127, 255]
                lut_y = [255, 127, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D2":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 159, 179, 198, 216, 232, 245, 255]
                lut_y = [255, 247, 237, 220, 199, 175, 148, 122, 97, 73, 51, 33, 18, 6, 2, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D3":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 159, 179, 198, 254,255]
                lut_y = [255, 239, 220, 189, 155, 120, 86, 58, 37, 21, 8, 2, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D4":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 116, 138, 170,255]
                lut_y = [255, 224, 189, 141, 95, 57, 29, 12, 4, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D5":
            for b in range(batch_size):
                lut_x = [0, 10, 23, 38, 56, 75, 95, 120,255]
                lut_y = [255, 198, 141, 77, 35, 12, 2, 0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="D6 NARROW":
            for b in range(batch_size):
                lut_x = [0, 4, 10, 16, 23, 30, 38, 47, 56, 138,139,255]
                lut_y = [255, 208, 153, 113, 77, 45, 23, 10, 4, 0,0,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="(A) DARK":
            for b in range(batch_size):
                lut_x = [0, 35, 100]
                lut_y = [255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="(B) MID-DARK":
            for b in range(batch_size):
                lut_x = [0, 29, 64, 99, 164]
                lut_y = [104, 190, 255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="(C) CENTER":
            for b in range(batch_size):
                lut_x = [28, 93, 128, 163,228 ]
                lut_y = [0, 190, 255, 190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="(D) MID-LIGHT":
            for b in range(batch_size):
                lut_x = [0, 91, 156, 191, 226, 255]
                lut_y = [0, 0,  190,  255, 190, 101]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="(E) LIGHT":
            for b in range(batch_size):
                lut_x = [0,155, 220, 255]
                lut_y = [0, 0, 190, 255]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

# STRICT MAKS = STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =  STRICT MAKS =
        elif lum_mask=="[0] STRICT DARK":
            for b in range(batch_size):
                lut_x = [0, 20,70]
                lut_y = [255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[1] STRICT":
            for b in range(batch_size):
                lut_x = [0,   6, 26, 46, 96]
                lut_y = [167,190,255,190, 0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain,image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[2] STRICT":
            for b in range(batch_size):
                lut_x = [0, 31, 51,  71, 121]
                lut_y = [72,190,255,190,  0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[3] STRICT":
            for b in range(batch_size):
                lut_x = [7,57,77,97,147]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[4] STRICT":
            for b in range(batch_size):
                lut_x = [32,82,102,122,172]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[5] STRICT CENTER":
            for b in range(batch_size):
                lut_x = [58,108,128,148,198]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[6] STRICT":
            for b in range(batch_size):
                lut_x = [83,133,153,173,223]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img


        elif lum_mask=="[7] STRICT":
            for b in range(batch_size):
                lut_x = [109,159,179,199,249]
                lut_y = [0,190,255,190,0]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[8] STRICT":
            for b in range(batch_size):
                lut_x = [134,184,204,224,255]
                lut_y = [0,190,255,190,72]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[9] STRICT":
            for b in range(batch_size):
                lut_x = [160,210,230,250,255]
                lut_y = [0,190,255,190,72]
                lut_x = np.array(lut_x)
                lut_y = np.array(lut_y)
                out_img = apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="[10] STRICT LIGHT":
             for b in range(batch_size):
                lut_x = [185, 235,255]
                lut_x = np.array(lut_x)
                lut_y = [0,190,255]
                lut_y = np.array(lut_y)
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="M":
            lut_y=make_step(10)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info=info_image(lut_x, lut_y*lum_mask_gain, image[b].numpy(), make_info_image) #out is npyarray img

        elif lum_mask=="M2":
            lut_y=make_step(50)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="M3":
            lut_y=make_step(100)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="M4":
            lut_y=make_step(150)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

        elif lum_mask=="M5 WIDE":
            lut_y=make_step(200)
            lut_y = np.array(lut_y)
            for b in range(batch_size):
                out_img=apply_curve(lut_x, lut_y*lum_mask_gain, image[b].numpy(), lum_channel)
                img_info = info_image(lut_x, lut_y * lum_mask_gain, image[b].numpy(), make_info_image)  # out is npyarray img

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

        else:        
            
            return (image, )
        

        # #PIL.ImageOps.equalize(image, mask=None)
        # if lum_maskEQ=="yes":
        #     print('Making mask Equalization...')
        #     out_img=ImageOps.equalize(out_img, mask=None )

        if lum_mask_smooth>0:
            print('Making mask Blur...')
            out_img = out_img.filter(ImageFilter.GaussianBlur(lum_mask_smooth))                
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

    if lum_channel=='ALL':
        hist = im.convert('L').histogram()
    elif lum_channel=='R':
        hist = r / np.max(r)

    elif lum_channel=='G':
        hist = g / np.max(g)

    elif lum_channel=='B':
        hist = b / np.max(b)

    else:
        print('Unknown image channel, must be: ALL, R, G, B.')
        return Exception

    hist = (np.array(hist) / np.max(np.array(hist)))
    #hist=np.array(hist)
    hist = hist * 255

########################

    # x = np.linspace(0, 255, 256)
    # x = x.astype(int)

    fig = plt.figure()
    fig.patch.set_facecolor((.5, .5, .5))
    ax = fig.add_subplot()
#    f, ax = plt.subplots(1)
    ax.set_facecolor((.5, .5, .5))

    #plot histogram
    plt.plot(hist, color=(.2, .2, .2), alpha=0.3)
    #plt.fill(hist, color=(.2, .2, .2), alpha=0.3)
    if lum_channel=='ALL':
        plt.fill_between(x, hist, color=(.2, .2, .2), alpha=0.3)
    elif lum_channel=='R':
        plt.fill_between(x, hist, color=(.2, 0, 0), alpha=0.3)
    elif lum_channel=='G':
        plt.fill_between(x, hist, color=(0, .2, 0), alpha=0.3)
    elif lum_channel=='B':
        plt.fill_between(x, hist, color=(0, 0, .2), alpha=0.3)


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
    out = []
    if lum_channel=='ALL':
        for band in [R, G, B]:
            out.append(source[band].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='R':
        out.append(source[0].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='G':
        out.append(source[1].point(lut_u8))
        out_mask = Image.merge('RGB', out)
    elif lum_channel=='B':
        out.append(source[2].point(lut_u8))
        out_mask = Image.merge('RGB', out)

    out_mask = out_mask.convert('L')

    #return MASK
    return out_mask


class LumColorCorrect:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                
                "temperature": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 5
                }),
                "hue": ("FLOAT", {
                    "default": 0,
                    "min": -90,
                    "max": 90,
                    "step": 5
                }),
                "brightness_lab": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 5
                }),
                "contrast_lab": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 5
                }),
                "saturation": ("FLOAT", {
                    "default": 0,
                    "min": -100,
                    "max": 100,
                    "step": 5
                }),
                "gamma": ("FLOAT", {
                    "default": 1,
                    "min": 0.2,
                    "max": 2.2,
                    "step": 0.1
                }),
                
                #===================================================
                "sharpen_factor": ("FLOAT", {
                    "default": 0,
                    "min": 0,
                    "max": 30,
                    "step": 0.2,
                }),
               
                
                
            },
        }

    RETURN_TYPES = ("IMAGE","MASK")
    FUNCTION = "lum_color_correct"

    CATEGORY = "MaelstromTools"

    def lum_color_correct(self, image: torch.Tensor, mask: torch.Tensor, temperature: float, hue: float, brightness_lab: float, contrast_lab: float, saturation: float, gamma: float, sharpen_factor):
        batch_size, height, width, _ = image.shape
        result = torch.zeros_like(image)

        brightness=brightness_lab
        brightness /= 100
        contrast=contrast_lab
        contrast /= 100
        saturation /= 100
        temperature /= 100

        brightness = 1 + brightness
        contrast = 1 + contrast
        saturation = 1 + saturation

        for b in range(batch_size):
            tensor_image = image[b].numpy()
            
            mask=mask.numpy()
            mask=Image.fromarray((mask * 255).astype(np.uint8)).convert('L')
            
            modified_image = Image.fromarray((tensor_image * 255).astype(np.uint8))
            #image_start=modified_image
            
            # brightness
            image_lab = modified_image.convert('RGB', 'Lab')
            # Adjust the L (Lightness) channel
            image_lab[:, :, 0] = image_lab[:, :, 0] * brightness_lab

            # Clip values to valid range (0-100 for L)
            image_lab[:, :, 0] = np.clip(image_lab[:, :, 0], 0, 100)

            # Convert back to RGB
            image_rgb = image_lab.convert(image_lab, 'Lab', 'RGB')
            modified_image=Image.fromarray(np.uint8(image_rgb * 255)) #back to Pillow

            #rgb
            #modified_image = ImageEnhance.Brightness(modified_image).enhance(brightness)

            # contrast
#            modified_image = ImageEnhance.Contrast(modified_image).enhance(contrast)
#            modified_image = np.array(modified_image).astype(np.float32)

            # Convert to LAB color space
            image_lab = modified_image.convert('LAB')
            image_np = np.array(image_lab)

            # Separate L (lightness) channel
            L = image_np[:, :, 0]

            # Adjust contrast of L channel
            L_adjusted = (L - 128) * contrast_lab + 128

            # Clip values to valid range (0-255)
            L_adjusted = np.clip(L_adjusted, 0, 255).astype(np.uint8)

            # Combine adjusted L channel with original a and b channels
            image_np[:, :, 0] = L_adjusted
            modified_image = Image.fromarray(image_np, 'LAB').convert('RGB')

            # temperature
            if temperature > 0:
                modified_image[:, :, 0] *= 1 + temperature
                modified_image[:, :, 1] *= 1 + temperature * 0.4
            elif temperature < 0:
                modified_image[:, :, 2] *= 1 - temperature
            modified_image = np.clip(modified_image, 0, 255)/255

            # gamma
            modified_image = np.clip(np.power(modified_image, gamma), 0, 1)

            # saturation
            hls_img = cv2.cvtColor(modified_image, cv2.COLOR_RGB2HLS)
            hls_img[:, :, 2] = np.clip(saturation*hls_img[:, :, 2], 0, 1)
            modified_image = cv2.cvtColor(hls_img, cv2.COLOR_HLS2RGB) * 255

            # hue
            hsv_img = cv2.cvtColor(modified_image, cv2.COLOR_RGB2HSV)
            hsv_img[:, :, 0] = (hsv_img[:, :, 0] + hue) % 360
            modified_image = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2RGB)

            modified_image = modified_image.astype(np.uint8)

            #convert to PILLOW 
            im1_pil=image_start
            im2_pil=Image.fromarray(modified_image)
            print('Type im1 info :', type(im1_pil), im1_pil.getbands(), im1_pil.size )            
            print('Type im2 info:', type(im2_pil), im2_pil.getbands(), im2_pil.size  ) 
            print('Type MASK info:', type(mask), mask.getbands(), mask.size  )             
            #making composite with smoothed mask
#            out_pil_image = Image.composite(im1_pil, im2_pil, mask)
# start sharpen
            
            enhancer = ImageEnhance.Sharpness(im2_pil)
 
            im2_pil = enhancer.enhance(sharpen_factor)
       

# end sharpen

            out_pil_image = Image.composite(im2_pil,im1_pil, mask)
            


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

#def sharpen(self, image: torch.Tensor, sharpen_radius: int, sigma:float, alpha: float):

    
    
# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "Example": Sqresize,
    "LumMasks": LumMasks,    
    "LumColorCorrect": LumColorCorrect,    
    "BlendMasked": BlendMasked,        

}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "Example": "Resize to Square with fill",
    "LumMasks": "LuminocityMaskCreate",
    "LumColorCorrect": "LumMaskColorCorrect",        
    "BlendMasked": "LumBlendImages",     
}

