import torch 

from torch import nn, Tensor




class MLPBlock(nn.Module):
    def __init__(self, d_input:int=600, d_model:int=256, d_ffn:int=1024):
        super().__init__()
        
        self.layernorm = nn.LayerNorm(d_model + d_input)
        self.linear1 = nn.Linear(d_model + d_input, d_ffn)
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(d_ffn, d_model + d_input)
        
        self.block = nn.Sequential(
            self.layernorm, self.linear1, self.activation, self.linear2
        )
    
    def forward(self, x:Tensor):
        x_orig = x
        x = self.block.forward(x)
        return x + x_orig

class MLPDenoiser(nn.Module):
    def __init__(self, d_input:int=600, d_model:int=256, d_ffn:int=1024, nlayer:int=3):
        super().__init__()
        
        self.blocks = nn.Sequential(
            *[MLPBlock(d_input=d_input, d_model=d_model, d_ffn=d_ffn) for i in range(nlayer)]
        )
        
        self.out_proj = nn.Linear(d_input + d_model, d_input)
        
    
    def forward(self, x:Tensor):
        '''x in shape of [B, L, E]'''
        return self.out_proj(self.blocks.forward(x))
        

from torch.nn import MultiheadAttention

class CAMLPBlock(nn.Module):
    def __init__(self, 
                 d_model:int=256,
                 d_ffn:int=1024,
                 nhead: int=4,
                 dropout: float=0.1) -> None:
        super().__init__()
        
        
                    
        self.attention_layer = MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.hidden_layer = nn.Linear(d_model, d_ffn)
        self.activation = nn.SiLU()
        self.out_proj = nn.Linear(d_ffn, d_model)
        
        
        self.norm_layer1 = nn.LayerNorm(d_model)
        self.norm_layer2 = nn.LayerNorm(d_model)
        
        
    def forward(self, src:Tensor, conditon:Tensor):
        src_orig = src
        src,_ = self.attention_layer.forward(
            query=src, key=conditon, value=conditon
        )
        src = self.norm_layer1.forward(src + src_orig)
        
        src_orig2 = src
        src = self.hidden_layer.forward(src)
        src = self.activation.forward(src)
        src = self.out_proj.forward(src) + src_orig2
        return self.norm_layer2(src)

from src.utils.model_utils.embeddings import PositionalEncoding
            

class CAMLPDenoiser(nn.Module):
    def __init__(self,
                 d_input: int,
                 d_model: int,
                 d_ffn: int,
                 nlayer: int,
                 nhead: int,
                 dropout: float=0.1) -> None:
        super().__init__()
        
        # self.shared_weight = nn.Parameter(torch.randn(d_input, d_model))
        
        self.blocks = nn.ModuleList(
                      [CAMLPBlock(
                                  d_model=d_model,
                                  nhead=nhead,
                                  d_ffn=d_ffn,
                                  dropout=dropout)
                       for i in range(nlayer)]
        )
        
        self.pe = PositionalEncoding(d_model=d_model, max_seq_len=1000)
        
        self.in_proj = nn.Linear(d_input, d_model)
        # self.in_proj.weight = self.shared_weight
        self.out_proj = nn.Linear(d_model, d_input)
        # self.out_proj.weight = nn.Parameter(self.shared_weight.T.clone())
    
    def forward(self, src:Tensor, condition:Tensor):
        src = self.in_proj.forward(src)
        
        src = self.pe.forward(src)
        
        for layer in self.blocks:
            src = layer.forward(src, condition)
        
        src = self.out_proj.forward(src)
        
        return src