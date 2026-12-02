import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from src.retrievers.models.encoder import TransformerEncoder


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased") # get the bert tokenizer from huggingface

# We then write an input text which is in the same domain (finance) as the rest of FiQA
# That way the model should be able to create the connections between words
text = "I will invest my money instead of paying off my mortgage"

# the encoder is defined as in the yaml file which gave the best result
def make_encoder():
    return TransformerEncoder(
        pooling_type = 'mean', # mean | cls | max
        emb_dim = 256,
        n_heads = 4,
        n_layers = 2,
        feed_forward_dim = 1024,
        vocab_size = 30522,
        max_len = 256)
# The weights are found in training and saved in a separate file.


# We now plot the attention
# It is plotted for each of the four heads in both layers.
n_heads = 4
n_layers = 2

def plot_attention(encoder, text, filename):
    encoder.eval() # evaluatin mode
    tokens = tokenizer(text, return_tensors="pt")
    with torch.no_grad(): #  no training on this example
        encoder(tokens["input_ids"], tokens["attention_mask"])

    labels = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0])
    labels = labels[1:-1] # remove starting and end token
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), constrained_layout=True)

    # attention_weights saved in MultiHeadAttention, only the second layer
    weights = encoder.layers[1].attention.attention_weights[0]

    for h, ax in enumerate(axes.flat):
        im = ax.imshow(weights[h][1:-1, 1:-1], cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(f"Layer 2, head {h + 1}")


    fig.colorbar(im, ax=axes, label="Attention weight", shrink=0.8)
    plt.savefig(filename, dpi=200)
    plt.close()


trained = make_encoder()
checkpoint = torch.load("best_dpr_checkpoint.pt", map_location="cpu")
trained.load_state_dict(checkpoint["query_encoder"]) # get the trained weights
plot_attention(trained, text, "attention_trained.png")
