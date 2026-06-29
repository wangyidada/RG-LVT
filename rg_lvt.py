import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange

class ds_conv3d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, 
                 stride=1, dilation=[1,3,5]):
        super().__init__()
        assert kernel_size==3, 'only support kernel size 3 now'
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.act = nn.SiLU(True)
        self.ds_conv1 = nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=self.stride, padding=dilation[0], dilation=dilation[0])
        self.ds_conv2 = nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=self.stride, padding=dilation[1], dilation=dilation[1])
        self.ds_conv3 = nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=self.stride, padding=dilation[2], dilation=dilation[2])

    def forward(self, x):
        x1 = self.act(self.ds_conv1(x))
        x2 = self.act(self.ds_conv2(x))
        x3 = self.act(self.ds_conv3(x))

        output = x1 + x2 + x3
        return output
    

class shared_ds_conv3d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, 
                 stride=1, dilation=[1,3,5]):
        super().__init__()
        assert kernel_size==3, 'only support kernel size 3 now'
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.act = nn.SiLU(True)
        self.conv_weight = nn.Parameter(torch.randn(out_planes, in_planes, kernel_size, kernel_size, kernel_size))

    def forward(self, x):
        x1 = F.conv3d(x,  self.conv_weight, stride=self.stride, padding=self.dilation[0], dilation=self.dilation[0])
        x1 = self.act(x1)
        
        x2 = F.conv3d(x,  self.conv_weight, stride=self.stride, padding=self.dilation[1], dilation=self.dilation[1])
        x2 = self.act(x2)

        x3 = F.conv3d(x,  self.conv_weight, stride=self.stride, padding=self.dilation[2], dilation=self.dilation[2])
        x3 = self.act(x3)

        output = x1 + x2 + x3
        return output


class CSA(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, kernel_size=3, padding=1, stride=2,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        head_dim = out_dim // num_heads
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.scale = head_dim**-0.5
        
        self.attn = nn.Linear(in_dim, kernel_size**6 * num_heads)
        self.attn_drop = nn.Dropout(attn_drop)

        self.unfold = nn.Unfold(kernel_size=kernel_size, padding=padding, stride=stride)

        self.pool = nn.AvgPool3d(kernel_size=stride, stride=stride, ceil_mode=True)
      
        self.weight = nn.Conv3d(
            self.kernel_size**3*out_dim, 
            self.kernel_size**3*out_dim, 
            1, 
            stride=1, padding=0, dilation=1, 
            groups=self.kernel_size**3
        )
 
        
        self.proj = nn.Linear(out_dim, out_dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x, v=None):
        B, H, W, D, _ = x.shape
        h, w, d = math.ceil(H / self.stride), math.ceil(W / self.stride), math.ceil(D / self.stride)
        
        attn = self.pool(x.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)

        attn = self.attn(attn).reshape(B, h * w * d, self.num_heads, self.kernel_size**3,
                self.kernel_size**3).permute(0, 2, 1, 3, 4)
        
        attn = (attn * self.scale).softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        v = x.permute(0, 4, 1, 2, 3)
        v = self.unfold(v)

        v = v.reshape(B, self.out_dim, self.kernel_size**3, h*w*d).permute(0,3,2,1)
        v = v.reshape(B*h*w*d, self.kernel_size**3*self.out_dim, 1, 1, 1)
        v = self.weight(v)
        v = v.reshape(B, h*w*d, self.kernel_size**3, self.num_heads, 
                      self.out_dim//self.num_heads).permute(0,3,1,2,4).contiguous()
        
        x = (attn @ v).permute(0, 1, 4, 3, 2)

        x = x.reshape(B, self.out_dim * self.kernel_size**3, h * w * d)

        x = F.fold(x, output_size=(H, W, D), kernel_size=self.kernel_size, 
                   padding=self.padding, stride=self.stride)

        x = self.proj(x.permute(0, 2, 3, 4, 1))
        x = self.proj_drop(x)
        return x



class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None,
                 out_features=None, drop=0., with_depconv=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.with_depconv = with_depconv
        
        if self.with_depconv:
            self.fc1 = nn.Conv3d(
                in_features, hidden_features, 1, stride=1, padding=0, dilation=1, 
                groups=1, bias=True,
            )
            self.depconv = nn.Conv3d(
                hidden_features, hidden_features, 3, stride=1, padding=1, dilation=1, 
                groups=hidden_features, bias=True,
            )
            self.act = nn.GELU()
            self.fc2 = nn.Conv3d(
                hidden_features, out_features, 1, stride=1, padding=0, dilation=1, 
                groups=1, bias=True,
            )
        else:
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        
    def forward(self, x):
        if self.with_depconv:
            x = x.permute(0, 4, 1, 2, 3).contiguous()
            x = self.fc1(x)
            x = self.depconv(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            x = self.drop(x)
            x = x.permute(0, 2, 3, 4, 1).contiguous()
            return x
        else:
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            x = self.drop(x)
            return x
    
class Attention(nn.Module):
    def __init__(
        self, 
        dim, num_heads=8, asa_num=3, use_rasa =True,
        qk_scale=None, attn_drop=0., 
        proj_drop=0., sr_ratio=1, linear=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.asa_num = asa_num
        self.use_rasa = use_rasa
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        self.linear = linear
        self.sr_ratio = sr_ratio
        
        if not linear:
            if sr_ratio > 1:
                self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=sr_ratio)
                self.norm = nn.LayerNorm(dim)
        else:
            self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
            self.norm = nn.LayerNorm(dim)
        
        if self.use_rasa:
            self.ds = shared_ds_conv3d(dim, dim, kernel_size=3, stride=1, dilation=[1,3,5])
            if self.asa_num > 1:
                self.silu = nn.SiLU(True)


    def _inner_attention(self, x):
        B, H, W, D, C = x.shape
        q = self.q(x).reshape(B, H*W*D, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        if self.use_rasa:
            q = q.permute(0,1,3,2).reshape(B, self.dim, H, W, D).contiguous()
            q = self.ds(q)
            q = q.reshape(B, self.num_heads, self.dim//self.num_heads, H*W*D).permute(0,1,3,2).contiguous()
    
        if not self.linear:
            if self.sr_ratio > 1:
                x_ = x.permute(0, 4, 1, 2, 3)
                x_ = self.sr(x_).permute(0, 2, 3, 4, 1)
                x_ = self.norm(x_)
                kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            else:
                kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, H, W, D, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
                
    def forward(self, x):
        if self.use_rasa:
            x_in = x
            x = self._inner_attention(x)
            if self.asa_num > 1:
                x = self.silu(x)
            for _ in range(self.asa_num-1):
                x = x + x_in
                x_in = x
                x = self._inner_attention(x)
                x = self.silu(x)
        else:
            x = self._inner_attention(x)
        return x


class CrossAttention(nn.Module):
    def __init__(
        self, 
        dim, num_heads=8, asa_num=3, use_rasa =True,
        qk_scale=None, attn_drop=0., 
        proj_drop=0., sr_ratio=1, linear=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.asa_num = asa_num
        self.use_rasa = use_rasa
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.q_ref = nn.Linear(dim, dim)
        self.kv_ref = nn.Linear(dim, dim * 2)
        self.attn_drop_ref = nn.Dropout(attn_drop)
        self.proj_ref = nn.Linear(dim, dim)
        self.proj_drop_ref = nn.Dropout(proj_drop)
        
        self.linear = linear
        self.sr_ratio = sr_ratio
        
        if not linear:
            if sr_ratio > 1:
                self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=sr_ratio)
                self.norm = nn.LayerNorm(dim)
                self.sr_ref = nn.Conv3d(dim, dim, kernel_size=1, stride=sr_ratio)
                self.norm_ref = nn.LayerNorm(dim)
        else:
            self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
            self.norm = nn.LayerNorm(dim)
            self.sr_ref = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
            self.norm_ref = nn.LayerNorm(dim)
        
        if self.use_rasa:
            self.ds = shared_ds_conv3d(dim, dim, kernel_size=3, stride=1, dilation=[1,3,5])
            self.ds_ref = shared_ds_conv3d(dim, dim, kernel_size=3, stride=1, dilation=[1,3,5])
            if self.asa_num > 1:
                self.silu = nn.SiLU(True)
                self.silu_ref = nn.SiLU(True)


    def _inner_attention(self, x, ref_x):
        B, H, W, D, C = x.shape
        B_ref, _, _, _, _ = ref_x.shape
        q = self.q(x).reshape(B, H*W*D, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        q = q.permute(0,1,3,2).reshape(B, self.dim, H, W, D).contiguous()
        q = self.ds(q)
        q = q.reshape(B, self.num_heads, self.dim//self.num_heads, H*W*D).permute(0,1,3,2).contiguous()
        ref_q = self.q_ref(ref_x).reshape(B_ref, H*W*D, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        ref_q = ref_q.permute(0,1,3,2).reshape(B_ref, self.dim, H, W, D).contiguous()
        ref_q = self.ds_ref(ref_q)
        ref_q = ref_q.reshape(B_ref, self.num_heads, self.dim//self.num_heads, H*W*D).permute(0,1,3,2).contiguous()

        if not self.linear:
            if self.sr_ratio > 1:
                x_ = x.permute(0, 4, 1, 2, 3)
                x_ = self.sr(x_).permute(0, 2, 3, 4, 1)
                x_ = self.norm(x_)
                kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

                ref_x_ = ref_x.permute(0, 4, 1, 2, 3)
                ref_x_ = self.sr_ref(ref_x_).permute(0, 2, 3, 4, 1)
                ref_x_ = self.norm_ref(ref_x_)
                ref_kv = self.kv_ref(ref_x_).reshape(B_ref, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            else:
                kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
                ref_kv = self.kv_ref(ref_x).reshape(B_ref, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        ref_k, ref_v = ref_kv[0], ref_kv[1]

        q = rearrange(q.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=q.shape[-1])

        k = rearrange(k.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=k.shape[-1])
        v = rearrange(v.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=v.shape[-1])

        ref_q = rearrange(ref_q.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=ref_q.shape[-1])

        ref_k = rearrange(ref_k.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=ref_k.shape[-1])
        ref_v = rearrange(ref_v.permute(1, 0, 2, 3), 'h b d n -> h (b d) n', n=ref_v.shape[-1])
        

        attn = (q @ ref_k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        attn_ref = (ref_q @ k.transpose(-2, -1)) * self.scale
        attn_ref = attn_ref.softmax(dim=-1)
        attn_ref = self.attn_drop_ref(attn_ref)

        x = rearrange((attn @ ref_v), 'h (b d) n -> h b d n', b=B)
        x = x.permute(1, 2, 3, 0).reshape(B, H*W*D, C).reshape(B, H, W, D, C)
        x = self.proj(x)
        x_out = self.proj_drop(x)

        ref_out = rearrange((attn_ref @ v), 'h (b d) n -> h b d n', b=B_ref)
        ref_out = ref_out.permute(1, 2, 3, 0).reshape(B_ref, H*W*D, C).reshape(B_ref, H, W, D, C)
        ref_out = self.proj_ref(ref_out)
        ref_out = self.proj_drop_ref(ref_out)

        return x_out, ref_out
                
    def forward(self, x, ref_x):
        if self.use_rasa:
            x_in = x
            ref_in = ref_x
            x, ref_x = self._inner_attention(x, ref_x)
            if self.asa_num > 1:
                x = self.silu(x)
                ref_x = self.silu_ref(ref_x)

            for _ in range(self.asa_num-1):
                x = x + x_in
                ref_x = ref_x + ref_in
                x_in = x
                ref_in = ref_x
                x, ref_x = self._inner_attention(x, ref_x)
                x = self.silu(x)
                ref_x = self.silu_ref(ref_x)

        else:
            x, ref_x = self._inner_attention(x, ref_x)
        
        return x, ref_x

class RASATransformer_block(nn.Module):
    def __init__(self, dim,
                 num_heads=1, mlp_ratio=3., attn_drop=0.,
                 drop_ratio=0., sr_ratio=1,
                 with_depconv=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)

        self.attn = Attention(dim, num_heads=num_heads, asa_num=3, 
                              use_rasa =True, attn_drop=attn_drop, 
                              proj_drop=drop_ratio, sr_ratio=sr_ratio)
        
        self.drop = nn.Dropout(drop_ratio)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop = drop_ratio,
            with_depconv=with_depconv)
        
    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x
    
class CrossRASATransformer_block(nn.Module):
    def __init__(self, dim,
                 num_heads=1, mlp_ratio=3., attn_drop=0.,
                 drop_ratio=0., sr_ratio=1,
                 with_depconv=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm1_ref = nn.LayerNorm(dim)

        self.attn = CrossAttention(dim, num_heads=num_heads, asa_num=3, 
                              use_rasa =True, attn_drop=attn_drop, 
                              proj_drop=drop_ratio, sr_ratio=sr_ratio)
        
        self.drop = nn.Dropout(drop_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.norm2_ref = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop = drop_ratio,
            with_depconv=with_depconv)
        
        self.mlp_ref = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop = drop_ratio,
            with_depconv=with_depconv)
        
    def forward(self, data):
        x = data[0]
        ref_x = data[1]
        x_out, ref_x_out = self.attn(self.norm1(x), self.norm1_ref(ref_x))
        x_out = x + self.drop(x_out)
        ref_x_out = ref_x + self.drop(ref_x_out)

        x_out = x_out + self.drop(self.mlp(self.norm2(x_out)))
        ref_x_out = ref_x_out + self.drop(self.mlp_ref(self.norm2_ref(ref_x_out)))
        return [x_out, ref_x_out]


class InputEmbed(nn.Module):
    def __init__(self, in_chans=3, out_dim=64):
        super().__init__()
        self.conv1 = nn.Conv3d(in_chans, out_dim, kernel_size=3, padding=1, stride=2)
        self.norm1 = nn.BatchNorm3d(out_dim)
        self.act1 = nn.GELU()

        self.conv2 = nn.Conv3d(out_dim, out_dim, kernel_size=3, padding=1)
        self.norm2 = nn.BatchNorm3d(out_dim)
        self.act2 = nn.GELU()

    def forward(self, x):
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.act2(self.norm2(self.conv2(x)))
        x = x.permute(0,2,3,4,1)
        return x
    


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3, embed_dim=64):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=stride, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x.permute(0,4,1,2,3)
        x = self.proj(x)
        x = x.permute(0,2,3,4,1)
        x = self.norm(x)
        return x
    
class OverlapPatchEmbedRef(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3, embed_dim=64):
        super().__init__()
        self.embed1 = OverlapPatchEmbed(patch_size=patch_size, stride=stride, in_chans=in_chans, embed_dim=embed_dim)
        self.embed2 = OverlapPatchEmbed(patch_size=patch_size, stride=stride, in_chans=in_chans, embed_dim=embed_dim)

    def forward(self, data):
        x = data[0]
        ref_x = data[1]
        x = self.embed1(x)
        ref_x = self.embed2(ref_x)
        return [x, ref_x]


class LVT(nn.Module):
    def __init__(self, layers, embed_dims=None, num_heads=None,
                 mlp_ratios=None, mlp_depconv=None, sr_ratios=[1,1,1,1], 
                 attn_drop_rate=0., drop_rate=0.):

        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.mlp_depconv = mlp_depconv
        self.sr_ratios = sr_ratios
        self.layers = layers
        
        network = []
        for stage_idx in range(len(layers)):
            _patch_embed = OverlapPatchEmbed(
            patch_size = 3,
            stride = 2,
            in_chans = embed_dims[0] if stage_idx == 0 else embed_dims[stage_idx-1],
            embed_dim = embed_dims[stage_idx],
            )

            drop_rate = drop_rate if stage_idx == 0 else max(0, (drop_rate - 0.1)) 
            _blocks = []

            for _ in range(layers[stage_idx]):
                _blocks.append(RASATransformer_block(
                    dim=embed_dims[stage_idx],
                    num_heads=num_heads[stage_idx], 
                    mlp_ratio=mlp_ratios[stage_idx], 
                    attn_drop=attn_drop_rate,
                    drop_ratio=drop_rate, 
                    sr_ratio=sr_ratios[stage_idx],
                    with_depconv = mlp_depconv[stage_idx]
                    ))

            _blocks = nn.Sequential(*_blocks)
            network.append(nn.Sequential(
                _patch_embed,
                _blocks
            ))
        
        self.backbone = nn.ModuleList(network)
  
    def forward(self, x):
        for stage in self.backbone:
            x = stage(x)
        return x


class Ref_LVT(nn.Module):
    def __init__(self, layers, embed_dims=None, num_heads=None,
                 mlp_ratios=None, mlp_depconv=None, sr_ratios=[1,1,1,1], 
                 attn_drop_rate=0., drop_rate=0.):

        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.mlp_depconv = mlp_depconv
        self.sr_ratios = sr_ratios
        self.layers = layers

        network = []
        for stage_idx in range(len(layers)):
            _patch_embed = OverlapPatchEmbedRef(
            patch_size = 3,
            stride = 2,
            in_chans = embed_dims[0] if stage_idx == 0 else embed_dims[stage_idx-1],
            embed_dim = embed_dims[stage_idx],
            )

            drop_rate = drop_rate if stage_idx == 0 else max(0, (drop_rate - 0.1)) 
            _blocks = []

            for _ in range(layers[stage_idx]):
                _blocks.append(CrossRASATransformer_block(
                    dim=embed_dims[stage_idx],
                    num_heads=num_heads[stage_idx], 
                    mlp_ratio=mlp_ratios[stage_idx], 
                    attn_drop=attn_drop_rate,
                    drop_ratio=drop_rate, 
                    sr_ratio=sr_ratios[stage_idx],
                    with_depconv = mlp_depconv[stage_idx]
                    ))

            _blocks = nn.Sequential(*_blocks)
            network.append(nn.Sequential(
                _patch_embed,
                _blocks
            ))
        
        self.backbone = nn.ModuleList(network)

    def forward(self, x, ref_x):
        for stage in self.backbone:
             [x, ref_x] = stage([x, ref_x])
        return x, ref_x


class RGLVT(nn.Module):
    def __init__(self, layers, ref_num, 
                 num_classes=2,in_chans=16,
                 embed_dims=None, num_heads=None,
                 mlp_ratios=None, mlp_depconv=None, sr_ratios=[1,1,1,1], 
                 attn_drop_rate=0., drop_rate=0.):

        super().__init__()
        self.ref_num = ref_num
        self.inputembed = InputEmbed(in_chans=in_chans, out_dim=embed_dims[0])
        self.inputembed_ref_pos = InputEmbed(in_chans=in_chans, out_dim=embed_dims[0])
        self.inputembed_ref_neg = InputEmbed(in_chans=in_chans, out_dim=embed_dims[0])

        self.lvt = LVT(
            layers=layers, embed_dims=embed_dims, num_heads=num_heads,
            mlp_ratios=mlp_ratios, mlp_depconv=mlp_depconv, sr_ratios=sr_ratios, 
            attn_drop_rate=attn_drop_rate, drop_rate=drop_rate
        )
        
        self.ref_lvt = Ref_LVT(
            layers=layers, embed_dims=embed_dims, num_heads=num_heads,
            mlp_ratios=mlp_ratios, mlp_depconv=mlp_depconv, sr_ratios=sr_ratios, 
            attn_drop_rate=attn_drop_rate, drop_rate=drop_rate
        )
        
        self.norm = nn.LayerNorm(embed_dims[-1])
        self.head = nn.Linear(embed_dims[-1], num_classes)

        self.norm_pos = nn.LayerNorm(embed_dims[-1])
        self.head_pos = nn.Linear(embed_dims[-1], num_classes)

        self.norm_neg = nn.LayerNorm(embed_dims[-1])
        self.head_neg = nn.Linear(embed_dims[-1], num_classes)
  
    def forward(self, data):
        ref_x_pos, ref_x_neg, x_in = data[0], data[1], data[2]

        x_in = self.inputembed(x_in)
        ref_x_pos = self.inputembed_ref_pos(ref_x_pos)
        ref_x_neg = self.inputembed_ref_neg(ref_x_neg)

        x = self.lvt(x_in)
        x = self.norm(x)
        out = self.head(x.mean(dim=(1,2,3)))


        f_pos, _ = self.ref_lvt(x_in, ref_x_pos)
        f_pos = self.norm_pos(f_pos)
        pos_out = self.head_pos(f_pos.mean(dim=(1,2,3)))

        f_neg, _ = self.ref_lvt(x_in, ref_x_neg)
        f_neg = self.norm_neg(f_neg)
        neg_out = self.head_neg(f_neg.mean(dim=(1,2,3)))

        return pos_out, neg_out, out
