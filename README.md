# Environment Setup and Running the Demo Apps

To set up your environment and run the demo applications, follow these steps:

1.  **Create a Virtual Environment (Recommended)**
    It's good practice to use a virtual environment to manage dependencies.
    ```bash
    python -m venv venv
    ```

2.  **Activate the Virtual Environment**
    *   **On Windows:**
        ```bash
        .\venv\Scripts\activate
        ```
    *   **On macOS/Linux:**
        ```bash
        source venv/bin/activate
        ```

3.  **Install Dependencies**
    Install all the necessary Python packages. You can create a `requirements.txt` file or install them directly.
    ```bash
    pip install streamlit pandas numpy scikit-learn shap matplotlib
    ```
    (If you have a `requirements.txt` file, you would run `pip install -r requirements.txt`)

4.  **Run the Demo Applications**
    Each demo application is likely a separate Python file (e.g., `app1.py`, `app2.py`, etc.). To run a Streamlit app:
    ```bash
    streamlit run your_demo_app_name.py
    ```
    Replace `your_demo_app_name.py` with the actual filename of each demo application you want to run.

    For example, if your apps are named `demo_app1.py`, `demo_app2.py`, `demo_app3.py`, and `demo_app4.py`:
    ```bash
    streamlit run demo_app1.py
    streamlit run demo_app2.py
    streamlit run demo_app3.py
    streamlit run demo_app4.py
    ```
