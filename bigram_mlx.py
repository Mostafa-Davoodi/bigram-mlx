import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

# hyperparameters
batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
eval_iters = 200
# ------------

mx.random.seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]  # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l])  # decoder: take a list of integers, output a string

# Train and test splits
data = mx.array(encode(text))
n = int(0.9 * len(data))  # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = mx.random.randint(0, len(data) - block_size, shape=(batch_size,)).tolist()
    x = mx.stack([data[i:i+block_size] for i in ix])
    y = mx.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

def estimate_loss():
    out = {}
    for split in ['train', 'val']:
        losses = []
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            mx.eval(loss)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    return out

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def __call__(self, idx, targets=None):
        # idx and targets are both (B, T) array of integers
        logits = self.token_embedding_table(idx)  # (B, T, C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.reshape(B * T, C)
            targets = targets.reshape(B * T)
            loss = nn.losses.cross_entropy(logits, targets).mean()

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions
            logits, _ = self(idx)
            # focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # sample from the distribution (mx.random.categorical takes logits directly)
            idx_next = mx.random.categorical(logits)  # (B,)
            idx_next = idx_next[:, None]              # (B, 1)
            # append sampled index to the running sequence
            idx = mx.concatenate([idx, idx_next], axis=1)  # (B, T+1)
        mx.eval(idx)
        return idx

model = BigramLanguageModel(vocab_size)

# create an MLX optimizer
optimizer = optim.AdamW(learning_rate=learning_rate)

def loss_fn(model, x, y):
    _, loss = model(x, y)
    return loss

loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss and gradients, then update
    loss, grads = loss_and_grad_fn(model, xb, yb)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)

# generate from the model
context = mx.zeros((1, 1), dtype=mx.int32)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))
