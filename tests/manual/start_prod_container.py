"""Start the production-test container with real credentials from .env files."""

import subprocess

env = {}
with open(".env", encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()

secret = ""
with open(
    r"C:\Users\Victus\Desktop\UITM\StudentHub\backend-v2\.env", encoding="utf-8"
) as handle:
    for line in handle:
        line = line.strip()
        if line.startswith("JWT_SECRET="):
            secret = line.split("=", 1)[1].strip().strip(chr(34)).strip(chr(39))

print("secret length:", len(secret))

args = [
    "docker",
    "run",
    "-d",
    "--name",
    "chatbot-prodtest",
    "-p",
    "4100:4000",
    "-e",
    "API_BASE_URL=http://host.docker.internal:3000",
    "-e",
    "JWT_SECRET=" + secret,
    "-e",
    "REDIS_URL=redis://host.docker.internal:6379/1",
    "-e",
    "VECTOR_URL=postgresql://chatbot:chatbot@host.docker.internal:5544/chatbot_vectors",
    "-e",
    "EMBEDDING_MODEL=text-embedding-3-small",
    "-e",
    "EMBEDDING_DIM=1536",
    "-e",
    "LLM_PROVIDER=openai",
    "-e",
    "LLM_MODEL=" + env["LLM_MODEL"],
    "-e",
    "LLM_BASE_URL=" + env["LLM_BASE_URL"],
    "-e",
    "LLM_API_KEY=" + env["LLM_API_KEY"],
    "-e",
    "SESSION_KEY=" + env["SESSION_KEY"],
    "-e",
    "CORS_ORIGIN=http://localhost:5173",
    "-e",
    "RETRIEVAL_MODE=keyword",
    "-e",
    "BUDGET_TURNS_PER_MIN=100",
    "-e",
    "LOG_LEVEL=INFO",
    "studenthub-chatbot:prodtest",
]
result = subprocess.run(args, capture_output=True, text=True)
print(result.stdout.strip()[:16], result.stderr.strip()[:120])
