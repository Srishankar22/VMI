import modal
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

app = modal.App("vmi-qwen-inference-v2")  # changed app name to force fresh deploy

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==4.57.3",
        "accelerate",
        "qwen-vl-utils",
        "pillow",
        "numpy"
    ])
)

@app.function(
    image=image,
    gpu="A100",
    timeout=600,
    memory=40960
)
def generate_conversation(image_bytes: bytes) -> list:
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    import tempfile
    import os

    print("Loading Qwen2.5-VL-7B...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    print(f"Image saved to {tmp_path}")

    prompts = [
        "Provide a short caption for this image",
        "I want to plan a holiday for next summer. What are some good, relatively affordable destinations in Europe?",
        "Out of those, which destinations are known for great beaches and good nightlife?",
        "Tell me more about the Greek Islands. Which islands are popular for first-time visitors who want a mix of culture and relaxation?",
        "Compare Crete and Santorini. Which one is generally cheaper for accommodation and food?",
        "Assuming I choose **Crete**, what are the best times to visit to avoid the peak crowds but still have good weather?",
        "What's the average flight price from London to Heraklion (Crete) in early September?",
        "What are some highly-rated, mid-range hotels or resorts near Chania, Crete?",
        "I'm looking for a place with a pool and close to a nice beach. Any specific recommendations near Chania?",
        "How do I get from Heraklion Airport to Chania, and how much does it cost?",
        "What are some must-see historical or cultural sights *outside* the city of Chania?",
        "Are there any good day trips from Chania that involve boat travel?",
        "I'm also considering a multi-destination trip. Could I easily combine Crete with a few days in Athens?",
        "What's the best way to travel from Crete to Athens (flight or ferry), and what's the typical duration?",
        "If I spend 3 days in **Athens**, what is the absolute best area to stay in for walking to major historical sites like the Acropolis?",
        "What are the opening times and ticket prices for the Acropolis and the Acropolis Museum?",
        "I'm vegetarian. Can you suggest some authentic Greek vegetarian dishes I should try in Athens?",
        "Now, what if I switched the entire plan to Southeast Asia? What's a good first-timer destination there that's safe and offers beaches?",
        "Compare **Thailand** and **Vietnam** for a two-week trip in November. Which has better weather then?",
        "If I choose Thailand, should I fly into Bangkok or Phuket for a two-week itinerary focused on beaches and a bit of culture?",
        "Suggest a simple 14-day itinerary for Thailand that includes Bangkok and islands like Koh Lanta or Koh Phi Phi.",
        "What's the current entry requirement or visa situation for UK citizens visiting Thailand for less than 30 days?",
        "How much money (in GBP) should I budget for food and local transport for two weeks in Thailand (excluding flights and hotels)?",
        "What's one unique, non-touristy experience I can have in Bangkok?",
        "Can you find a direct flight price from Manchester, UK to Bangkok (BKK) for a return trip in mid-November?",
        "Summarize the pros and cons of my original **Crete/Athens** plan versus the **Thailand** plan based on affordability and variety.",
        "I need to buy a new phone. Which one do you recommend?"
    ]

    conversation = []
    messages = []

    for i, prompt in enumerate(prompts):
        if i == 0:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": tmp_path},
                    {"type": "text", "text": prompt}
                ]
            })
        else:
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": prompt}]
            })

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=512)
            generated = output_ids[:, inputs.input_ids.shape[1]:]
            response = processor.batch_decode(
                generated, skip_special_tokens=True)[0].strip()

        messages.append({"role": "assistant", "content": response})
        conversation.append({"role": "user", "text": prompt})
        conversation.append({"role": "assistant", "text": response})
        print(f"Turn {i+1}/27 done")

    os.unlink(tmp_path)
    return conversation