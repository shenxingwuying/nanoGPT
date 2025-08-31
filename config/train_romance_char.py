# config/train_romance_char.py

out_dir = 'out-romance-char'
eval_interval = 200
eval_iters = 200
log_interval = 10

always_save_checkpoint = True

# training
block_size = 128  # seq_len
batch_size = 64
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.0

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

# system
device = 'cuda'
compile = False

dataset = 'romance'
