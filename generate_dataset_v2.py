import pandas as pd
import random
import os

random.seed(42)

categories = {
    "Account Access": [
        "Unable to login to my account",
        "Password reset link not working",
        "Account locked after multiple attempts",
        "Cannot access my profile",
        "Forgot my password"
    ],
    "Billing": [
        "Payment failed during checkout",
        "Incorrect invoice generated",
        "Charged twice for my subscription",
        "Refund not received",
        "Billing amount is incorrect"
    ],
    "Technical Support": [
        "Application crashes on startup",
        "Server is down",
        "Website loading very slowly",
        "Database connection failed",
        "Production server outage"
    ],
    "Complaint": [
        "Poor customer support experience",
        "Service quality is unacceptable",
        "Very disappointed with the product",
        "Issue has not been resolved",
        "Repeated service failures"
    ],
    "Cancellation": [
        "Cancel my subscription",
        "Close my account permanently",
        "Terminate the service",
        "Cancel premium membership",
        "Stop automatic renewal"
    ],
    "General Inquiry": [
        "Need information about your services",
        "How does the premium plan work?",
        "What are your business hours?",
        "Where can I find documentation?",
        "How can I contact support?"
    ]
}

customer_types = [
    "Regular",
    "Premium",
    "Enterprise",
    "VIP"
]

sla_levels = [
    "Standard",
    "Gold",
    "Platinum",
    "Critical"
]

business_impacts = [
    "Low",
    "Medium",
    "High",
    "Critical"
]

source_channels = [
    "Email",
    "Chat",
    "Phone",
    "Portal"
]

impact_score = {
    "Low":0,
    "Medium":1,
    "High":2,
    "Critical":3
}

customer_score = {
    "Regular":0,
    "Premium":1,
    "Enterprise":2,
    "VIP":3
}

sla_score = {
    "Standard":0,
    "Gold":1,
    "Platinum":2,
    "Critical":3
}

rows = []

for i in range(100000):

    category = random.choice(list(categories.keys()))

    ticket = random.choice(categories[category])

    customer = random.choices(
        customer_types,
        weights=[60,20,15,5]
    )[0]

    sla = random.choices(
        sla_levels,
        weights=[55,25,15,5]
    )[0]

    impact = random.choices(
        business_impacts,
        weights=[45,30,20,5]
    )[0]

    source = random.choice(source_channels)

    users = random.randint(1,3000)

    score = (
        impact_score[impact]
        + customer_score[customer]
        + sla_score[sla]
    )

    if users > 1000:
        score += 3
    elif users > 500:
        score += 2
    elif users > 50:
        score += 1

    urgent_words = [
        "server",
        "crashes",
        "failed",
        "locked",
        "payment",
        "outage"
    ]

    if any(word in ticket.lower() for word in urgent_words):
        score += 2

    if score <= 3:
        priority = "Low"
    elif score <= 7:
        priority = "Medium"
    else:
        priority = "High"

    rows.append([
        ticket,
        category,
        customer,
        sla,
        impact,
        users,
        source,
        priority
    ])

df = pd.DataFrame(
    rows,
    columns=[
        "ticket_text",
        "category",
        "customer_type",
        "sla_level",
        "business_impact",
        "affected_users",
        "source_channel",
        "priority"
    ]
)

os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/final_dataset_v2.csv",
    index=False
)

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nPriority Distribution")
print(df["priority"].value_counts())

print("\nCategory Distribution")
print(df["category"].value_counts())

print("\nSaved as data/final_dataset_v2.csv")