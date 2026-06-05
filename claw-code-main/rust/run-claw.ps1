$env:HOME = $env:USERPROFILE
Remove-Item Env:\ANTHROPIC_API_KEY -ErrorAction Ignore
Remove-Item Env:\ANTHROPIC_AUTH_TOKEN -ErrorAction Ignore
$env:OPENAI_API_KEY = "ollama"
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"

# You can change the model name below to match whichever one you downloaded!
cargo run --bin claw -- --model qwen2.5-coder:14b
