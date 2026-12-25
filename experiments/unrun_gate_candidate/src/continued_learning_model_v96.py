"""UNFROZEN remote-only public-model and exact V43 lineage loader.

Loading a historical protected endpoint does not qualify its new full-answer
behavior or capability headroom. New qualification and all numerical/learning
gates remain mandatory. No credentials or checkpoint binaries are uploaded.
"""
from pathlib import Path,PurePosixPath
import hashlib,json,re,stat,zipfile
from v43_full_selected_overlay_v94 import remote_guard,MODEL,REVISION
import independent_operator_foundation_v83 as lineage


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def named_sha(values):
    remote_guard()
    h=hashlib.sha256()
    for name,value in values.items():
        h.update(name.encode()+b'\0');flat=value.detach().reshape(-1)
        for offset in range(0,flat.numel(),262144):h.update(flat[offset:offset+262144].cpu().numpy().tobytes())
    return h.hexdigest()


def load_public(protocol,check):
    remote_guard()  # BEFORE any neural-backend import, download or model load.
    from importlib.metadata import version
    import torch
    assert dict(torch=torch.__version__,numpy=version('numpy'),transformers=version('transformers'),safetensors=version('safetensors'))==protocol['required_runtime_versions']
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    torch.set_num_threads(2);torch.manual_seed(protocol['seed']);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False)
    tokenizer_paths={name:Path(hf_hub_download(MODEL,name,revision=REVISION,token=False)) for name in protocol['tokenizer_files_sha256']}
    assert {name:file_sha(path) for name,path in tokenizer_paths.items()}==protocol['tokenizer_files_sha256']
    public=Path(hf_hub_download(MODEL,'model.safetensors',revision=REVISION,token=False))
    assert public.stat().st_size==988097824 and file_sha(public)=='fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
    check()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.float32,
        attn_implementation='eager',use_safetensors=True,token=False).cuda().eval().requires_grad_(False)
    c=model.config
    assert c._commit_hash==REVISION and c.model_type=='qwen2' and c._attn_implementation=='eager'
    assert (c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_attention_heads,c.num_key_value_heads,c.vocab_size)==(896,4864,24,14,2,151936)
    assert sum(w.numel() for w in model.parameters())==494032768
    assert all(w.dtype==torch.float32 and not w.requires_grad for w in model.parameters())
    whole=named_sha(dict(model.named_parameters()));assert whole==protocol['whole_public_named_sha256']
    specials=sorted(int(k) for k,v in tokenizer.added_tokens_decoder.items() if v.special)
    assert specials==protocol['all_special_token_ids']
    eos=model.generation_config.eos_token_id
    assert set(eos if isinstance(eos,list) else [eos])|{tokenizer.eos_token_id}=={151643,151645}
    check()
    environment=dict(model=MODEL,revision=REVISION,torch=torch.__version__,numpy=version('numpy'),
        transformers=version('transformers'),safetensors=version('safetensors'),gpu=torch.cuda.get_device_name(),
        fp32=True,eager=True,tf32=False,whole_public_named_sha256=whole,model_forward_calls_before_integrity=0,
        public_safetensors_bytes=public.stat().st_size,public_safetensors_sha256=file_sha(public),
        tokenizer_files_sha256={n:file_sha(path) for n,path in tokenizer_paths.items()},all_special_token_ids=specials)
    return model,tokenizer,environment


def exact_v43_checkpoint(output_path,uncompressed_cap_bytes,check):
    remote_guard()
    assert Path('/kaggle/input').is_dir(), 'Exact own private kernel_source mount, never a credential/binary upload'
    assert 0<uncompressed_cap_bytes<=2*1024**3
    output_path=Path(output_path);assert not output_path.exists() and not output_path.is_symlink()
    archives=[]
    for path in Path('/kaggle/input').rglob('pilot_results.zip'):
        check()
        # Read-only provider mount links are permitted only through the exact
        # pinned archive bytes/SHA. Archive-member links remain forbidden.
        if path.is_file() and path.stat().st_size==lineage.PARENT_ARCHIVE_BYTES and file_sha(path)==lineage.PARENT_ARCHIVE_SHA256:archives.append(path)
    assert len(archives)==1, 'One exact pinned own-account V43 archive required'
    candidates=[]
    with zipfile.ZipFile(archives[0]) as z:
        entries=z.infolist();assert len(entries)<5000 and sum(i.file_size for i in entries)<=uncompressed_cap_bytes
        assert len({i.filename for i in entries})==len(entries)
        for entry in entries:
            path=PurePosixPath(entry.filename)
            assert path.parts and not path.is_absolute() and '..' not in path.parts and '\\' not in entry.filename
            assert '\x00' not in entry.filename and not re.match(r'^[A-Za-z]:',entry.filename)
            assert path.as_posix()==entry.filename.rstrip('/') and not stat.S_ISLNK(entry.external_attr>>16)
            if path.name=='final.pt' and 0<entry.file_size<=40*1024**2:
                body=z.read(entry);check()
                if hashlib.sha256(body).hexdigest()==lineage.PARENT_CHECKPOINT_SHA256:candidates.append((entry.filename,body))
    assert len(candidates)==1
    member,body=candidates[0];output_path.parent.mkdir(parents=True,exist_ok=True)
    with output_path.open('xb') as f:f.write(body)
    assert file_sha(output_path)==lineage.PARENT_CHECKPOINT_SHA256
    check()
    return dict(parent_kernel=lineage.PARENT_KERNEL,parent_archive_bytes=lineage.PARENT_ARCHIVE_BYTES,
        parent_archive_sha256=lineage.PARENT_ARCHIVE_SHA256,parent_checkpoint_sha256=lineage.PARENT_CHECKPOINT_SHA256,
        parent_checkpoint_bytes=len(body),member=member,exact_protected_FINAL_not_failed_intermediate=True,
        full_generation_and_useful_learning_qualification_STILL_REQUIRED=True)
