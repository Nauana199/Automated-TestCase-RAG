Automated Test Case Generator

The Automated Test Case Generator is a web-based application built with Streamlit to automatically generate JUnit test cases (version 4.12 or 5) for Java code. It supports testing both public and private methods (using Java Reflection API) and leverages AI models such as Llama3 (Ollama), GPT-4o Mini (OpenAI), Llama3.3 (Groq), and Grok 3 Mini (xAI) to produce comprehensive test cases. The application uses ChromaDB for code embedding storage and supports both file uploads and direct code input.
Features

Java Code Analysis: Detects classes and methods (including private ones) from uploaded or pasted Java code.
Test Case Generation: Generates JUnit test cases for selected methods, covering typical and edge cases.
AI Model Selection: Choose between Llama3, GPT-4o Mini, Llama3.3, or Grok 3 Mini for test case generation.
History Storage: Saves generated test cases in a JSON file for future reference.
Intuitive Interface: User-friendly Streamlit UI with file upload, code input, and history browsing capabilities.

Prerequisites

Python 3.8 or higher
Git installed for cloning the repository
API keys for OpenAI, Groq, and xAI (if using these models)
Java 17+ (for testing generated JUnit test cases)

Installation

Create a Virtual Environment (optional but recommended):
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install Dependencies:Ensure you have the requirements.txt file with the following:
chromadb==0.4.15
sentence-transformers==2.2.2
streamlit==1.24.0
ollama==0.1.7
python-dotenv==1.0.1
openai==1.47.0
groq==0.11.0
tenacity==9.0.0

Install them using:
pip install -r requirements.txt


Set Up Environment Variables:Create a .env file in the project root with the following:
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
GROK_API_TOKEN=your_xai_api_token

Replace your_openai_api_key, your_groq_api_key, and your_xai_api_token with your actual API keys.


Usage

Run the Application:
streamlit run app.py

Replace app.py with the name of your main Python script (e.g., the file containing the provided code).

Access the Web Interface:Open your browser and go to http://localhost:8501. You will see the Streamlit interface with four tabs:

Upload Files: Upload Java files to analyze and generate test cases.
Write Code: Paste Java code directly for analysis.
Generate Tests: Select methods and generate JUnit test cases.
History: View and download previously generated test cases.


Generate Test Cases:

Upload Java files or paste code in the respective tabs.
Select methods to test or choose "Generate tests for all methods."
Choose an AI model (Llama3, GPT-4o Mini, Llama3.3, or Grok 3 Mini) and JUnit version (4.12 or 5).
Click "Generate JUnit Tests" to create and download test cases.


View Logs:

Check test_case_generator.log in the project directory for detailed logs and error messages.



Example
Input Java Code:
public class Calculator {
    public int add(int a, int b) {
        return a + b;
    }
    
    private int subtract(int a, int b) {
        return a - b;
    }
}

Generated Test Case (JUnit 5, example):
@Test
void testAddPositive() throws Exception {
    Calculator calc = new Calculator();
    int result = calc.add(2, 3);
    assertEquals(5, result);
}

Troubleshooting

API Key Errors: Ensure OPENAI_API_KEY, GROQ_API_KEY, and GROK_API_TOKEN are set in the .env file.
Large File Uploads: If uploading large APK or Java files (>100 MB), use Git LFS:git lfs install
git lfs track "*.apk"
git add .gitattributes
git add .
git commit -m "Add APK with LFS"
git push origin main


Dependency Issues: Verify Python version (3.8+) and run pip install -r requirements.txt again.
Push Errors: If you encounter failed to push some refs, run:git pull origin main --rebase
git push origin main



Contributing
Contributions are welcome! Please follow these steps:

Fork the repository.
Create a new branch (git checkout -b feature/your-feature).
Commit your changes (git commit -m "Add your feature").
Push to the branch (git push origin feature/your-feature).
Open a Pull Request.

License
This project is licensed under the MIT License. See the LICENSE file for details.
Contact
For issues or questions, open an issue on GitHub or contact Nauana199.
