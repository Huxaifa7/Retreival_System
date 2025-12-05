"""
Script to create sample data for testing the Enhanced IR System.

This script generates:
- Sample news articles in CSV and JSON formats
- Sample queries for testing
- Sample relevance judgments for evaluation

Usage:
    python scripts/create_sample_data.py [--num-articles N] [--output-dir DIR]
"""

import json
import csv
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import random


# Sample article templates
ARTICLE_TEMPLATES = [
    {
        "title": "Breakthrough in Artificial Intelligence Research",
        "content": "Scientists at MIT have developed a new machine learning algorithm that significantly improves natural language processing capabilities. The breakthrough could revolutionize how computers understand human language. Dr. Sarah Johnson, lead researcher, stated that the new approach combines deep learning with symbolic reasoning.",
        "category": "Technology",
        "author": "John Smith"
    },
    {
        "title": "Climate Change Summit Reaches Historic Agreement",
        "content": "World leaders gathered in Paris to address climate change concerns. The summit resulted in a landmark agreement to reduce carbon emissions by 50% over the next decade. Environmental organizations praised the commitment, while industry groups expressed concerns about implementation costs.",
        "category": "Environment",
        "author": "Emily Chen"
    },
    {
        "title": "New Medical Treatment Shows Promise for Cancer Patients",
        "content": "Researchers at Johns Hopkins University have discovered a novel immunotherapy treatment that shows remarkable results in clinical trials. The treatment harnesses the body's immune system to target cancer cells more effectively. Dr. Michael Brown reported a 70% success rate in early-stage patients.",
        "category": "Health",
        "author": "David Wilson"
    },
    {
        "title": "Tech Giant Announces Revolutionary Smartphone",
        "content": "Apple unveiled its latest iPhone model featuring advanced AI capabilities and improved battery life. The new device includes a neural processing unit that enables real-time language translation and enhanced photography features. Industry analysts predict strong sales in the upcoming quarter.",
        "category": "Technology",
        "author": "Lisa Anderson"
    },
    {
        "title": "Stock Market Reaches All-Time High",
        "content": "The Dow Jones Industrial Average closed at a record high today, driven by strong earnings reports from major technology companies. Investors showed confidence in the economic recovery, with trading volumes exceeding expectations. Financial experts recommend cautious optimism moving forward.",
        "category": "Business",
        "author": "Robert Taylor"
    },
    {
        "title": "Olympic Games Open with Spectacular Ceremony",
        "content": "The Summer Olympics began in Tokyo with an elaborate opening ceremony showcasing Japanese culture and technology. Athletes from 200 countries participated in the parade of nations. The games feature new sports including skateboarding and surfing, attracting younger audiences worldwide.",
        "category": "Sports",
        "author": "Maria Garcia"
    },
    {
        "title": "Renewable Energy Adoption Accelerates Globally",
        "content": "Solar and wind power installations reached record levels this year, according to the International Energy Agency. Countries worldwide are investing heavily in renewable infrastructure to meet climate goals. The cost of solar panels has decreased by 80% over the past decade, making clean energy more accessible.",
        "category": "Environment",
        "author": "James Lee"
    },
    {
        "title": "Breakthrough in Quantum Computing Announced",
        "content": "Google's quantum computing team achieved quantum supremacy by solving a complex problem in minutes that would take classical computers thousands of years. The milestone represents a significant step toward practical quantum applications. IBM and Microsoft are also racing to develop quantum technologies.",
        "category": "Technology",
        "author": "Sarah Martinez"
    },
    {
        "title": "Global Pandemic Response Improves with New Vaccine",
        "content": "Pharmaceutical companies developed an effective vaccine against the latest viral outbreak. Clinical trials showed 95% efficacy with minimal side effects. The World Health Organization approved emergency use, and distribution began in high-risk regions. Public health officials urge widespread vaccination.",
        "category": "Health",
        "author": "Thomas Anderson"
    },
    {
        "title": "Space Exploration Mission Discovers Water on Mars",
        "content": "NASA's Perseverance rover found evidence of ancient water flows on Mars, suggesting the planet may have once supported life. The discovery includes mineral deposits typically formed in the presence of water. Scientists are analyzing samples to understand Mars' geological history and potential for future colonization.",
        "category": "Science",
        "author": "Jennifer White"
    },
    {
        "title": "Education Reform Initiative Launches Nationwide",
        "content": "The Department of Education announced a comprehensive reform program focusing on STEM education and digital literacy. The initiative includes teacher training, updated curricula, and technology infrastructure improvements. Pilot programs in several states showed promising results with improved student outcomes.",
        "category": "Education",
        "author": "Michael Brown"
    },
    {
        "title": "Cybersecurity Threats Increase as Remote Work Expands",
        "content": "Security experts warn of rising cyberattacks targeting remote workers and cloud infrastructure. Companies are investing in advanced security measures including multi-factor authentication and zero-trust architectures. The FBI reported a 300% increase in reported cyber incidents compared to last year.",
        "category": "Technology",
        "author": "Amanda Johnson"
    },
    {
        "title": "Electric Vehicle Sales Surge in Major Markets",
        "content": "Electric vehicle adoption accelerated with Tesla, Ford, and General Motors reporting record sales. Government incentives and expanding charging infrastructure are driving consumer interest. Industry analysts predict electric vehicles will comprise 50% of new car sales by 2030.",
        "category": "Business",
        "author": "Christopher Davis"
    },
    {
        "title": "Archaeological Discovery Reveals Ancient Civilization",
        "content": "Archaeologists uncovered ruins of a previously unknown civilization in the Amazon rainforest. The site includes sophisticated irrigation systems and architectural structures dating back 3,000 years. The discovery challenges existing theories about pre-Columbian societies in South America.",
        "category": "Science",
        "author": "Patricia Wilson"
    },
    {
        "title": "Artificial Intelligence Ethics Guidelines Released",
        "content": "Leading technology companies and academic institutions published comprehensive AI ethics guidelines. The framework addresses bias, transparency, privacy, and accountability in AI systems. Regulators worldwide are considering the guidelines for future legislation on artificial intelligence.",
        "category": "Technology",
        "author": "Daniel Martinez"
    }
]


def generate_articles(num_articles=50):
    """Generate sample articles by expanding templates with variations."""
    articles = []
    base_date = datetime.now() - timedelta(days=365)
    
    for i in range(num_articles):
        # Select a template and add variations
        template = random.choice(ARTICLE_TEMPLATES)
        
        article = {
            "id": i + 1,
            "title": template["title"],
            "content": template["content"],
            "author": template["author"],
            "category": template["category"],
            "published_date": (base_date + timedelta(days=random.randint(0, 365))).strftime("%Y-%m-%d"),
            "source": random.choice(["TechNews", "ScienceDaily", "GlobalTimes", "HealthWatch", "BusinessInsider"]),
            "url": f"https://example.com/article/{i+1}"
        }
        
        articles.append(article)
    
    return articles


def save_articles_csv(articles, output_path):
    """Save articles to CSV format."""
    fieldnames = ["id", "title", "content", "author", "category", "published_date", "source", "url"]
    
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(articles)
    
    print(f"✓ Saved {len(articles)} articles to {output_path}")


def save_articles_json(articles, output_path):
    """Save articles to JSON format."""
    with open(output_path, 'w', encoding='utf-8') as jsonfile:
        json.dump(articles, jsonfile, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved {len(articles)} articles to {output_path}")


def generate_test_queries():
    """Generate sample queries for testing."""
    queries = [
        {
            "id": 1,
            "query": "artificial intelligence machine learning",
            "description": "Search for AI and ML articles"
        },
        {
            "id": 2,
            "query": "climate change environment",
            "description": "Environmental and climate topics"
        },
        {
            "id": 3,
            "query": "cancer treatment medical research",
            "description": "Medical research on cancer"
        },
        {
            "id": 4,
            "query": "quantum computing technology",
            "description": "Quantum computing advances"
        },
        {
            "id": 5,
            "query": "electric vehicles Tesla",
            "description": "Electric vehicle industry"
        },
        {
            "id": 6,
            "query": "COVID vaccine pandemic",
            "description": "Pandemic and vaccination"
        },
        {
            "id": 7,
            "query": "space exploration Mars NASA",
            "description": "Space missions and discoveries"
        },
        {
            "id": 8,
            "query": "cybersecurity threats",
            "description": "Security and cyber threats"
        },
        {
            "id": 9,
            "query": "renewable energy solar wind",
            "description": "Renewable energy sources"
        },
        {
            "id": 10,
            "query": "education reform STEM",
            "description": "Education and STEM programs"
        }
    ]
    
    return queries


def generate_relevance_judgments(queries, articles):
    """Generate sample relevance judgments for evaluation."""
    judgments = []
    
    # Simple keyword-based relevance (for demonstration)
    for query in queries:
        query_terms = set(query["query"].lower().split())
        relevant_docs = []
        
        for article in articles:
            # Check if article content contains query terms
            article_text = (article["title"] + " " + article["content"]).lower()
            matches = sum(1 for term in query_terms if term in article_text)
            
            if matches >= 2:  # At least 2 query terms match
                relevance_score = min(matches / len(query_terms), 1.0)
                relevant_docs.append({
                    "doc_id": article["id"],
                    "relevance": int(relevance_score * 3)  # 0-3 scale
                })
        
        judgments.append({
            "query_id": query["id"],
            "query": query["query"],
            "relevant_documents": relevant_docs[:10]  # Top 10 relevant docs
        })
    
    return judgments


def main():
    """Main function to create sample data."""
    parser = argparse.ArgumentParser(
        description="Create sample data for Enhanced IR System"
    )
    parser.add_argument(
        '--num-articles',
        type=int,
        default=50,
        help='Number of articles to generate (default: 50)'
    )
    parser.add_argument(
        '--output-dir',
        default='data/raw',
        help='Output directory for sample data (default: data/raw)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Enhanced IR System - Sample Data Generator")
    print("=" * 70)
    print()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate articles
    print(f"Generating {args.num_articles} sample articles...")
    articles = generate_articles(args.num_articles)
    
    # Save in both formats
    save_articles_csv(articles, output_dir / "sample_articles.csv")
    save_articles_json(articles, output_dir / "sample_articles.json")
    print()
    
    # Generate test queries
    print("Generating test queries...")
    queries = generate_test_queries()
    queries_path = output_dir / "test_queries.json"
    with open(queries_path, 'w', encoding='utf-8') as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {len(queries)} queries to {queries_path}")
    print()
    
    # Generate relevance judgments
    print("Generating relevance judgments...")
    judgments = generate_relevance_judgments(queries, articles)
    judgments_path = output_dir / "relevance_judgments.json"
    with open(judgments_path, 'w', encoding='utf-8') as f:
        json.dump(judgments, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved relevance judgments to {judgments_path}")
    print()
    
    print("=" * 70)
    print("✓ Sample data created successfully!")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  - {output_dir / 'sample_articles.csv'}")
    print(f"  - {output_dir / 'sample_articles.json'}")
    print(f"  - {output_dir / 'test_queries.json'}")
    print(f"  - {output_dir / 'relevance_judgments.json'}")
    print("\nNext steps:")
    print("  1. Ingest data: python -m src.cli ingest data/raw/sample_articles.csv")
    print("  2. Build indices: python -m src.cli index")
    print("  3. Run search: python -m src.cli search 'artificial intelligence'")


if __name__ == "__main__":
    main()
