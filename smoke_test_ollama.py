
import asyncio

from backend.inference.providers.ollama_provider import (
    OllamaProvider,
    OllamaProviderError,
)


async def main():
    provider = OllamaProvider()

    try:
        result = await provider.generate(
            prompt="Explain artificial intelligence in simple terms.",
            model="qwen2.5:1.5b",
            temperature=0.2,
            max_tokens=100,
        )

        print("\n========== OLLAMA LIVE TEST ==========")
        print("Status: SUCCESS")
        print("Model:", result.model)
        print("\nGenerated Answer:")
        print(result.response)
        print("\nInput Tokens:", result.input_tokens)
        print("Output Tokens:", result.output_tokens)
        print("Total Duration (ms):", result.total_duration_ms)
        print("Load Duration (ms):", result.load_duration_ms)
        print("======================================")

    except OllamaProviderError as exc:
        print("\nOLLAMA TEST FAILED")
        print("Reason:", exc)


if __name__ == "__main__":
    asyncio.run(main())
