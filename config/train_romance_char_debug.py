out_dir = 'out-romance-char-debug'
eval_interval = 20
eval_iters = 20
log_interval = 10

always_save_checkpoint = False

# training
block_size = 128
batch_size = 64
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.0

learning_rate = 1e-3
max_iters = 100
lr_decay_iters = 200
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 10

# system
device = 'cuda'
compile = False

dataset = 'romance'
