use hoshino_gguf::loader;
use hoshino_text::PromptTokenizer;
use std::path::Path;
fn main() {
    let path = Path::new("/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
    let gguf = loader::open_gguf(path).unwrap();
    let tok = PromptTokenizer::from_gguf(&gguf).unwrap();
    println!("gguf decode 318 = {:?}", tok.decode(&[318]));
    let tj = Path::new("/mnt/scratch/hf/hub/Qwen3.5-4B/tokenizer.json");
    if tj.is_file() {
        let tf = PromptTokenizer::from_file(tj).unwrap();
        println!("file decode 318 = {:?}", tf.decode(&[318]));
        println!("file encode = {:?}", tf.encode(" Paris").unwrap());
    } else {
        println!("no tokenizer.json at {}", tj.display());
    }
}
