"""Write the small hand-made evaluation set to data/eval/.

Everything here was written by hand for this project (synthetic people and
companies). Labels are assigned from the *role family* of each document, which
was decided when the document was written, before any scoring was run:

    2 = same role family (should rank highest)
    1 = adjacent family (transferable skills)
    0 = unrelated
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "eval"

JOBS = {
    "ml": """Machine Learning Engineer
Company: Kestrel Retail AI
What you'll do
- Build and ship demand-forecasting and ranking models
- Own the training pipeline from data to deployment
Requirements
- 2+ years of experience in machine learning engineering
- Python, scikit-learn, PyTorch, pandas, SQL
- Model deployment with Docker and a REST API (FastAPI or Flask)
- Strong grasp of model evaluation and cross-validation
Nice to have
- MLflow, AWS SageMaker, XGBoost
""",
    "nlp": """NLP / LLM Engineer
Company: Lexa Labs
Responsibilities
- Build retrieval-augmented generation (RAG) features over customer documents
- Evaluate and fine-tune large language models
Requirements
- 2+ years of experience with natural language processing
- Python, PyTorch, Hugging Face transformers
- Embeddings and vector databases (FAISS, Qdrant or pgvector)
- Prompt engineering and LLM evaluation
Nice to have
- LoRA fine-tuning, AI agents with tool use, FastAPI
""",
    "cv": """Computer Vision Engineer
Company: Orbit Robotics
What you'll do
- Develop object detection and image segmentation models for warehouse robots
- Optimise models for edge inference with ONNX / TensorRT
Requirements
- 3+ years of experience in computer vision
- Python and C++
- PyTorch, OpenCV
- Deep learning fundamentals
Nice to have
- Docker, Linux, ROS experience
""",
    "data": """Data Analyst
Company: Harbor Insurance
Responsibilities
- Build dashboards in Tableau or Power BI for business teams
- Run A/B testing analysis and report findings
Requirements
- 2+ years of experience in data analysis
- Advanced SQL and Excel
- Python with pandas, data visualization
- Statistics and hypothesis testing
Nice to have
- dbt, BigQuery or Snowflake
""",
    "backend": """Backend Engineer (Java)
Company: Ledgerline Payments
What you'll do
- Design microservices for our payments platform
Requirements
- 3+ years of experience building backend systems
- Java and Spring Boot
- PostgreSQL, Redis, Kafka
- REST API design, unit testing with JUnit
Nice to have
- Kubernetes, AWS, system design experience with distributed systems
""",
    "frontend": """Frontend Developer
Company: Pixelmint Studio
Responsibilities
- Build responsive web apps with React and TypeScript
Requirements
- 2+ years of experience in frontend development
- React, TypeScript, JavaScript, HTML, CSS
- Testing with Jest
Nice to have
- Next.js, GraphQL, Tailwind
""",
    "devops": """DevOps / Platform Engineer
Company: Cloudhaven
What you'll do
- Run our Kubernetes clusters and CI/CD pipelines
Requirements
- 3+ years of experience in DevOps or SRE roles
- Kubernetes, Docker, Terraform
- AWS or GCP
- Linux and Bash scripting
- Monitoring with Prometheus and Grafana
Nice to have
- Python or Go (Golang) scripting, GitHub Actions
""",
    "mobile": """iOS Developer
Company: Tidepool Health
Responsibilities
- Build and maintain our patient iOS app
Requirements
- 2+ years of experience in iOS development
- Swift, SwiftUI, UIKit, Xcode
- REST API integration, unit testing
Nice to have
- Kotlin / Android, Flutter
""",
}

CVS = {
    "ml_senior": (
        "ml",
        """Daniel Reyes
Machine Learning Engineer
Experience
ML Engineer, ShopFlow (Jan 2021 - Present)
- Built gradient boosting (XGBoost) demand forecasts that cut stock-outs 12%
- Served ranking models behind a FastAPI REST API in Docker on AWS
- Set up MLflow experiment tracking and cross-validation reports for every model
Skills: Python, scikit-learn, PyTorch, pandas, SQL, Docker, AWS, MLflow
Education
M.Sc. Computer Science (2018 - 2020)
""",
    ),
    "ml_junior": (
        "ml",
        """Mina Park
Graduate ML engineer
Experience
ML Intern, Fintra (Jun 2024 - Dec 2024)
- Trained scikit-learn and PyTorch classifiers for fraud detection, evaluated with cross-validation
- Wrote SQL and pandas feature pipelines
Projects
- Deployed a churn model with Flask and Docker
Education
B.Sc. Data Science (2021 - 2025)
""",
    ),
    "nlp_senior": (
        "nlp",
        """Priya Nair
NLP Engineer
Experience
NLP Engineer, DocuMind (Mar 2021 - Present)
- Built a retrieval-augmented generation assistant over 2M support documents using embeddings and Qdrant
- Fine-tuned LLMs with LoRA using Hugging Face and PyTorch; built an LLM evaluation harness
- Designed prompt engineering guidelines and tool-use AI agents served with FastAPI
Skills: Python, PyTorch, Hugging Face, NLP, FAISS, LLM, prompt engineering
""",
    ),
    "nlp_junior": (
        "nlp",
        """Tomás Silva
Junior NLP developer
Experience
Research Assistant, University NLP Lab (Sep 2023 - Aug 2025)
- Trained BERT text classification models with Hugging Face transformers for sentiment analysis
- Built a small RAG demo with sentence-transformers embeddings and FAISS
Skills: Python, PyTorch, natural language processing, prompt engineering
""",
    ),
    "cv_senior": (
        "cv",
        """Kenji Watanabe
Computer Vision Engineer
Experience
CV Engineer, AutoSense (Apr 2019 - Present)
- Developed object detection and image segmentation models in PyTorch for autonomous forklifts
- Optimised inference with ONNX and TensorRT in C++ on Linux edge devices
- Built OpenCV preprocessing pipelines and Docker-based training jobs
Skills: Python, C++, PyTorch, OpenCV, deep learning
""",
    ),
    "cv_junior": (
        "cv",
        """Lea Brandt
Computer vision graduate
Experience
Intern, MedImage (Feb 2024 - Jan 2025)
- Trained image classification CNNs in TensorFlow/Keras for X-ray screening
- Used OpenCV for image augmentation
Skills: Python, OpenCV, TensorFlow, neural networks
""",
    ),
    "data_senior": (
        "data",
        """Grace Liu
Data Analyst
Experience
Senior Data Analyst, Meridian Bank (May 2019 - Present)
- Built Tableau and Power BI dashboards used by 200 managers
- Ran A/B testing and hypothesis testing for pricing experiments
- Wrote advanced SQL in Snowflake and modelled data with dbt
Skills: SQL, Excel, Python, pandas, statistics, data visualization
""",
    ),
    "data_junior": (
        "data",
        """Omar Haddad
Junior analyst
Experience
Business Analyst Intern, RetailCo (Jun 2023 - May 2024)
- Cleaned sales data in Excel and SQL and presented weekly reports
- Built charts with matplotlib and pandas
Skills: Excel, SQL, Python, statistics
""",
    ),
    "backend_senior": (
        "backend",
        """Sofia Rossi
Backend Engineer
Experience
Senior Backend Engineer, PayRail (Jan 2018 - Present)
- Designed Java Spring Boot microservices processing 3M transactions a day
- Used PostgreSQL, Redis and Kafka; deployed on Kubernetes in AWS
- Led system design reviews for distributed systems; JUnit test coverage above 85%
Skills: Java, Spring Boot, REST APIs, SQL, Kafka, Redis
""",
    ),
    "backend_junior": (
        "backend",
        """Ivan Petrov
Junior backend developer
Experience
Backend Developer, ShopLocal (Mar 2023 - Present)
- Built REST APIs in Node.js with Express and MongoDB
- Wrote unit tests and maintained PostgreSQL schemas
Skills: JavaScript, Node.js, SQL, Git
""",
    ),
    "frontend_senior": (
        "frontend",
        """Chloe Martin
Frontend Engineer
Experience
Frontend Engineer, Brightweb (Jun 2019 - Present)
- Built a React and TypeScript design system with Tailwind and Next.js
- Introduced Jest unit testing and GraphQL data fetching
Skills: JavaScript, TypeScript, React, HTML, CSS
""",
    ),
    "frontend_junior": (
        "frontend",
        """Ahmed Karim
Junior web developer
Experience
Web Developer Intern, AgencyOne (Jan 2024 - Dec 2024)
- Built landing pages with HTML, CSS and JavaScript
- Converted a jQuery site to Vue.js
Skills: JavaScript, HTML, CSS, Vue
""",
    ),
    "devops_senior": (
        "devops",
        """Marta Kowalska
Platform Engineer
Experience
SRE, StreamCo (Feb 2018 - Present)
- Operated 40 Kubernetes clusters on AWS and GCP, provisioned with Terraform
- Built CI/CD with GitHub Actions and Jenkins; Docker image hardening
- Ran Prometheus and Grafana monitoring; on-call for Linux fleet
Skills: Kubernetes, Docker, Terraform, AWS, Bash, Python, Go (Golang)
""",
    ),
    "devops_junior": (
        "devops",
        """Lucas Oliveira
Junior DevOps engineer
Experience
DevOps Intern, HostIt (Jul 2023 - Jun 2024)
- Wrote Bash scripts and Dockerfiles; maintained Jenkins pipelines
- Managed Linux servers on Azure
Skills: Linux, Docker, Bash, Azure, Git
""",
    ),
    "mobile_senior": (
        "mobile",
        """Hana Sato
iOS Engineer
Experience
iOS Engineer, FitTrack (Aug 2019 - Present)
- Built SwiftUI and UIKit features in Swift for an app with 1M users
- Integrated REST APIs and wrote XCTest unit tests in Xcode
Skills: Swift, SwiftUI, iOS, Kotlin
""",
    ),
    "mobile_junior": (
        "mobile",
        """Ben Carter
Junior mobile developer
Experience
Mobile Developer, AppForge (Jan 2024 - Present)
- Built cross-platform apps with Flutter and Dart
- Published two Android apps written in Kotlin
Skills: Flutter, Android, Kotlin, Git
""",
    ),
}

ADJACENT = {
    "ml": {"nlp", "cv", "data"},
    "nlp": {"ml", "cv"},
    "cv": {"ml", "nlp"},
    "data": {"ml"},
    "backend": {"devops", "frontend"},
    "devops": {"backend"},
    "frontend": {"backend", "mobile"},
    "mobile": {"frontend"},
}


def main() -> None:
    (ROOT / "jobs").mkdir(parents=True, exist_ok=True)
    (ROOT / "cvs").mkdir(parents=True, exist_ok=True)
    for name, text in JOBS.items():
        (ROOT / "jobs" / f"{name}.txt").write_text(text, encoding="utf-8")
    labels = []
    for cv_name, (family, text) in CVS.items():
        (ROOT / "cvs" / f"{cv_name}.txt").write_text(text, encoding="utf-8")
        for job in JOBS:
            label = 2 if job == family else 1 if job in ADJACENT[family] else 0
            labels.append({"job": job, "cv": cv_name, "label": label})
    (ROOT / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    print(f"wrote {len(JOBS)} jobs, {len(CVS)} CVs, {len(labels)} labelled pairs to {ROOT}")


if __name__ == "__main__":
    main()
