# CHANGE hot swap code HERE
import torch
def bobr_barks(bobr, params):
	bobr.a2 += 1
	bobr.b2 += 1
	bobr.a3 = 400
	print(f'Dynamic code function, {bobr}')
#	print(f'All input params: {params}')
#	print(f'Text in node: {params[1]}')

	image=params[0]
	image = 1.0 - image

	for idx,cur_param in enumerate(params):
		print(f'Input param {idx}: {type(cur_param)}')

		if torch.is_tensor(cur_param):
			print(f'Param {idx} is tensor, size: {cur_param.size()}')
#	return '%s %s %s' % (bobr.a2, bobr.b2, bobr.a3)
	string = params[1]
	string = string + " processed in dynamic function"
	int_in= params[2]
	int_out= int_in+1
	outs = [image, string, int_out, params[3]]
	return outs

def del_empty_images(bobr, params):

	#new_image_batch = torch.ones(())
	new_image_batch =[]
	print(f'Params type: {type(params)}, size: {params.size()} ')
	if isinstance(params, list):
		print("your object is a list !")
	new_idx=1
	for idx,cur_param in enumerate(params):
		print(f'Input param {idx}: {type(cur_param)}')

		if torch.is_tensor(cur_param):
			max_of_pic=cur_param.max


			#print(f'Param {idx} is tensor, size: {cur_param.size()}, {len(cur_param)}')
			if torch.nonzero(cur_param).nelement() == 0:
				print(f'Param {idx} THIS TENSOR IS ALL ZEROS')
			else:
				new_image_batch.append(cur_param)
				new_idx = new_idx + 1

	print(f'New tensor size: {len(new_image_batch)}')

	xnew_from_stack = torch.stack(new_image_batch, 0)
	print(f'New tensor size stack : {xnew_from_stack.size()}')


	#print(f'Dynamic code function del_empty_images, {bobr}')
	#print(f'Params: {bobr}, {params}')
	image=xnew_from_stack
	image = 1.0 - image
	return xnew_from_stack

def del_empty_masks(bobr, params):

	#new_image_batch = torch.ones(())
	new_image_batch =[]
	print(f'Params type: {type(params)}, size: {params.size()} ')
	if isinstance(params, list):
		print("your object is a list !")
	new_idx=1
	for idx,cur_param in enumerate(params):
		print(f'Input param {idx}: {type(cur_param)}')

		if torch.is_tensor(cur_param):
			max_of_pic=cur_param.max


			print(f'Param {idx} is tensor, size: {cur_param.size()}, {len(cur_param)}')
			if torch.nonzero(cur_param).nelement() == 0:
				print(f'Param {idx} THIS TENSOR IS ALL ZEROS')
			else:
				new_image_batch.append(cur_param)
				new_idx = new_idx + 1

	print(f'New tensor size: {len(new_image_batch)}')

	xnew_from_stack = torch.stack(new_image_batch, 0)
	print(f'New tensor size stack : {xnew_from_stack.size()}')


	#print(f'Dynamic code function del_empty_images, {bobr}')
	#print(f'Params: {bobr}, {params}')
	image=xnew_from_stack
	image = 1.0 - image
	return xnew_from_stack