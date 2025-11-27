import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import time
import json
import requests
from typing import List, Dict, Any

# --- Ollama API Configuration ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3" # The model you pulled via 'ollama run llama3'

# --- Dataset Configuration ---
NUM_REVIEWS = 255
NUM_USERS = 507
NUM_PRODUCTS = 324
FRAUD_RATIO = 0.05 

NUM_MALICIOUS_USERS = int(NUM_USERS * FRAUD_RATIO)
NUM_FAKE_REVIEWS = int(NUM_REVIEWS * FRAUD_RATIO)

# --- Batch Configuration for Structured Output ---
# Request 10 reviews per API call to reduce the total number of calls
REVIEWS_PER_API_CALL = 10
MAX_API_CALLS = (NUM_REVIEWS + REVIEWS_PER_API_CALL - 1) // REVIEWS_PER_API_CALL
# Since it's local, no quota wait is needed, but a short pause is good for stability.
WAIT_TIME_SECONDS = 2 


# --- 1-2. Metadata Generation (Users & Products) ---
def generate_metadata(num_users, num_products):
    
    # --- Users Table ---
    print(f"Generating Users table with {num_users} rows...")
    user_ids = range(1000, 1000 + num_users)
    malicious_user_ids = random.sample(user_ids, NUM_MALICIOUS_USERS)
    users = []

    for user_id in user_ids:
        is_malicious = 1 if user_id in malicious_user_ids else 0
        
        if is_malicious:
            registration_days = random.randint(10, 90)
            total_purchases = random.randint(0, 5)
            total_reviews_posted = random.randint(20, 50) 
        else:
            registration_days = random.randint(100, 1800)
            total_purchases = random.randint(5, 100)
            total_reviews_posted = random.randint(1, 30)

        safe_purchases = total_purchases if total_purchases > 0 else 1
        velocity_factor = round(total_reviews_posted / safe_purchases, 2)
        
        users.append({'user_id': user_id, 'registration_days': registration_days, 'total_purchases': total_purchases, 'velocity_factor': velocity_factor, 'is_malicious': is_malicious})

    users_df = pd.DataFrame(users)
    malicious_user_ids = set(users_df[users_df['is_malicious'] == 1]['user_id'])

    # --- Products Table ---
    print(f"Generating Products table with {num_products} rows...")
    product_ids = range(500, 500 + num_products)
    categories = ['Electronics', 'Home & Kitchen', 'Apparel', 'Books', 'Toys', 'Health']
    products = []

    for product_id in product_ids:
        category = random.choice(categories)
        price_usd = round(random.uniform(5.00, 1000.00), 2)
        products.append({'product_id': product_id, 'category': category, 'price_usd': price_usd, 'avg_rating': None, 'total_reviews': None})

    products_df = pd.DataFrame(products)
    malicious_products = random.sample(list(product_ids), 100)

    # --- Reviews Metadata ---
    print(f"Preparing metadata for {NUM_REVIEWS} reviews...")
    review_metadata = []
    review_id_counter = 20000

    for i in range(NUM_REVIEWS):
        review_id_counter += 1
        is_fake = 1 if i < NUM_FAKE_REVIEWS else 0
        
        if is_fake:
            user_id = random.choice(list(malicious_user_ids))
            product_id = random.choice(malicious_products) 
            rating = random.choice([1, 5]) 
            start_date = datetime.now() - timedelta(days=30)
            review_date = start_date + timedelta(seconds=random.randint(0, 30*24*60*60))
        else:
            user_id = random.choice(list(users_df[users_df['is_malicious'] == 0]['user_id']))
            product_id = random.choice(list(product_ids))
            rating = random.randint(1, 5)
            start_date = datetime.now() - timedelta(days=730)
            review_date = start_date + timedelta(days=random.randint(0, 730))
            
        product_category = products_df[products_df['product_id'] == product_id]['category'].iloc[0]
        
        review_metadata.append({
            'review_id': review_id_counter, 'user_id': user_id, 'product_id': product_id, 'rating': rating,
            'review_date': review_date.strftime('%Y-%m-%d %H:%M:%S'), 
            'helpful_votes': random.randint(0, 20) if not is_fake else random.randint(0, 2),
            'is_fake': is_fake, 'product_category': product_category
        })
        
    return users_df, products_df, pd.DataFrame(review_metadata)


# --- 3. Structured Prompt Generator ---
def create_batch_prompt(batch_metadata: List[Dict[str, Any]]) -> str:
    """Generates a single prompt asking the model to return structured JSON for all reviews."""
    
    metadata_lines = []
    for item in batch_metadata:
        is_fake = item['is_fake']
        rating = item['rating']
        category = item['product_category']
        review_id = item['review_id']

        # Determine the linguistic requirement based on fraud status
        if is_fake:
            # Fraudulent: High rating but generic/unenthusiastic text (Discordance)
            tone = "very generic, short (5-75 words), and unenthusiastic or random bad comments on product"
            
        else:
            # Legitimate: Unique, detailed, varied length
            if rating >= 4:
                tone = f"highly detailed, enthusiastic, and unique (100-300 words)"
            elif rating <= 2:
                tone = f"highly critical, specific about a flaw, and unique (50-200 words)"
            else:
                tone = f"neutral, balanced, mentioning a pro and a con (30-100 words)"
        
        metadata_lines.append(f"| {review_id} | {rating} | {category} | {tone} |")

    metadata_table = "\n".join(metadata_lines)

    # Note: We must explicitly ask for JSON format for Llama to comply with the structured output
    prompt = f"""
    You are an expert content writer for an e-commerce data simulation company. Your task is to generate {len(batch_metadata)} unique, realistic customer reviews based on the provided metadata.

    **Instructions:**
    1. **Strictly adhere to the tone and length requirements** for each review.
    2. **Respond ONLY with the generated JSON array.** Do not include any text before or after the JSON.

    **Input Metadata:**
    | Review ID | Rating | Category | Tone/Length Requirement |
    |---|---|---|---|
    {metadata_table}

    **Output JSON Format (generate only this array):**
    [
      {{
        "review_id": [The ID from the table],
        "review_text": "[The generated, unique review text]"
      }},
      ... (all {len(batch_metadata)} items)
    ]
    """
    return prompt


# --- 4. Main Generation Loop ---
def generate_full_dataset_ollama(users_df, products_df, review_metadata_df):
    
    generated_reviews = []
    total_api_calls = MAX_API_CALLS

    print(f"\nStarting Ollama Generation: {total_api_calls} batches needed ({REVIEWS_PER_API_CALL} reviews/batch).")
    print(f"Total reviews: {NUM_REVIEWS}. This will take time depending on your system.")

    for batch_num in range(total_api_calls):
        start_index = batch_num * REVIEWS_PER_API_CALL
        end_index = min((batch_num + 1) * REVIEWS_PER_API_CALL, NUM_REVIEWS)
        current_batch_metadata = review_metadata_df.iloc[start_index:end_index].to_dict('records')
        
        print(f"\n--- Starting Batch {batch_num + 1}/{total_api_calls} (Reviews {start_index + 1} to {end_index}) ---")
        
        prompt = create_batch_prompt(current_batch_metadata)
        
        MAX_RETRIES = 3
        for attempt in range(MAX_RETRIES):
            try:
                # Ollama API Request
                response = requests.post(
                    OLLAMA_API_URL,
                    json={
                        "model": MODEL_NAME,
                        "prompt": prompt,
                        "stream": False, # Request the full response at once
                        "options": {
                            "temperature": 0.7,
                            "num_predict": 8000 # High value for long, structured JSON output
                        }
                    },
                    timeout=300 # Set a long timeout for local generation
                )
                
                response.raise_for_status() # Raise exception for bad status codes (4xx or 5xx)
                
                # Ollama API returns a single JSON response containing the 'response' key
                response_data = response.json()
                raw_json = response_data['response'].strip()
                
                # Llama 3 might enclose JSON in markdown ```json...```
                if raw_json.startswith("```"):
                    raw_json = raw_json.split('\n', 1)[1].rsplit('\n', 1)[0]
                
                batch_reviews = json.loads(raw_json)
                generated_reviews.extend(batch_reviews)
                print(f"  ✅ Successfully generated and parsed {len(batch_reviews)} reviews.")
                break 

            except Exception as e:
                print(f"  ❌ Ollama Error in Batch {batch_num + 1} (Attempt {attempt + 1}/{MAX_RETRIES}): {e}")
                print("  Make sure the Ollama server is running at http://localhost:11434.")
                
                if attempt < MAX_RETRIES - 1:
                    print(f"  Waiting {WAIT_TIME_SECONDS}s to retry...")
                    time.sleep(WAIT_TIME_SECONDS)
                else:
                    print("  !!! Max retries reached. Using fallback text for this batch.")
                    for item in current_batch_metadata:
                        generated_reviews.append({
                            "review_id": item['review_id'],
                            "review_text": f"Ollama generation failed. Review ID {item['review_id']} using fallback text."
                        })
                    break

        if batch_num < total_api_calls - 1:
            # Short wait between batches to ensure system stability
            time.sleep(WAIT_TIME_SECONDS)
        
    # --- 5. Post-Processing and Export ---
    
    # 5.1 Merge generated text back into the metadata
    text_df = pd.DataFrame(generated_reviews)
    text_df['review_id'] = text_df['review_id'].astype(int)
    final_reviews_df = review_metadata_df.merge(text_df, on='review_id', how='left')

    # Add derived features (EDA placeholders)
    final_reviews_df['review_length'] = final_reviews_df['review_text'].apply(lambda x: len(str(x).split()))
    final_reviews_df['sentiment_score'] = final_reviews_df.apply(
        lambda row: round(random.uniform(0.7, 1.0), 2) if row['rating'] >= 4 and row['is_fake'] == 0 
        else round(random.uniform(-1.0, -0.7), 2) if row['rating'] <= 2 and row['is_fake'] == 0 
        else round(random.uniform(0.1, 0.4), 2) if row['is_fake'] == 1 and row['rating'] == 5 
        else round(random.uniform(-0.4, -0.1), 2) if row['is_fake'] == 1 and row['rating'] == 1 
        else round(random.uniform(-0.2, 0.2), 2), axis=1
    )
    final_reviews_df['suspicion_score'] = None # Placeholder as requested
    
    # Select final columns and export to CSV files
    final_reviews_df = final_reviews_df[[
        'review_id', 'user_id', 'product_id', 'rating', 'review_date', 'review_text', 
        'review_length', 'helpful_votes', 'is_fake', 'sentiment_score', 'suspicion_score'
    ]]
    
    # --- Final Export to CSV ---
    print("\nExporting to CSV files...")
    users_df.to_csv('users.csv', index=False)
    products_df.to_csv('products.csv', index=False)
    final_reviews_df.to_csv('reviews.csv', index=False)

    print("✅ Generation Complete!")


# --- Run the full process ---
if __name__ == "__main__":
    users_df, products_df, review_metadata_df = generate_metadata(NUM_USERS, NUM_PRODUCTS)
    generate_full_dataset_ollama(users_df, products_df, review_metadata_df)