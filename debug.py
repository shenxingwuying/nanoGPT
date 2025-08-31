checkpoint = torch.load('out-romance-char-debug/ckpt.pt', map_location='cpu')
print(checkpoint.keys())
