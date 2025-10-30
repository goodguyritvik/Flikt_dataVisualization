import pandas as pd
import random

# Load data
df = pd.read_csv('customer_feedback_satisfaction.csv')

# Function to generate synthetic feedback
def generate_feedback(row):
    feedback_parts = []

    # Product Quality
    if row['ProductQuality'] <= 3:
        feedback_parts.append('The product quality was very poor and it broke easily.')
    elif row['ProductQuality'] <= 7:
        feedback_parts.append('The product quality was average, nothing special.')
    else:
        feedback_parts.append('The product quality was excellent and exceeded expectations.')

    # Service Quality
    if row['ServiceQuality'] <= 3:
        feedback_parts.append('The customer service was terrible and unhelpful.')
    elif row['ServiceQuality'] <= 7:
        feedback_parts.append('The customer service was okay but could be better.')
    else:
        feedback_parts.append('The customer service was outstanding and very responsive.')

    # Purchase Frequency
    if row['PurchaseFrequency'] <= 5:
        feedback_parts.append('I rarely purchase from this company.')
    elif row['PurchaseFrequency'] <= 10:
        feedback_parts.append('I purchase occasionally.')
    else:
        feedback_parts.append('I am a frequent buyer.')

    # Feedback Score
    if row['FeedbackScore'] == 'Low':
        feedback_parts.append('Overall, I am dissatisfied with the experience.')
    elif row['FeedbackScore'] == 'Medium':
        feedback_parts.append('Overall, the experience was decent.')
    else:
        feedback_parts.append('Overall, I am very satisfied.')

    # Add some random details
    extras = [
        f"As a {row['Age']} year old {row['Gender'].lower()} from {row['Country']}, I expected more.",
        f"Given my income level of {row['Income']}, the value for money was not great.",
        f"The loyalty program as a {row['LoyaltyLevel']} member needs improvement."
    ]
    feedback_parts.extend(random.sample(extras, 2))

    return ' '.join(feedback_parts)

# Generate feedback for first 10 rows as examples
sample_feedbacks = []
for i in range(10):
    row = df.iloc[i]
    feedback = generate_feedback(row)
    sample_feedbacks.append(feedback)
    print(f'Customer {i+1}: {feedback}')
    print()
