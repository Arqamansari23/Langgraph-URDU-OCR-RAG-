# Project Documentation

## Table of Contents

1.  [Project Overview](#1-project-overview)
    *   [Key Features](#key-features)
2.  [System Architecture](#2-system-architecture)
    *   [High-Level Architecture Diagram](#high-level-architecture-diagram)
3.  [Component Deep Dive](#3-component-deep-dive)
    *   [`main.py` - The Flask Backend](#31-mainpy---the-flask-backend)
    *   [`model.py` - The OCR Recognition Model](#32-modelpy---the-ocr-recognition-model)
    *   [`read.py` - Text Recognition](#33-readpy---text-recognition)
    *   [`utils.py` - Utility Functions](#34-utilspy---utility-functions)
    *   [RAG System (in `main.py`)](#35-rag-system-in-mainpy)
4.  [Workflows and Sequence Diagrams](#4-workflows-and-sequence-diagrams)
    *   [PDF Upload and Ingestion](#41-pdf-upload-and-ingestion)
    *   [Chat Query](#42-chat-query)
5.  [Setup and Installation](#5-setup-and-installation)
    *   [Prerequisites](#51-prerequisites)
    *   [Installation](#52-installation)
    *   [Running the Application](#53-running-the-application)
6.  [API Reference](#6-api-reference)
    *   [`POST /upload_and_ingest`](#61-post-upload_and_ingest)
    *   [`POST /chat`](#62-post-chat)
    *   [`POST /chat_stream`](#63-post-chat_stream)
    *   [`GET /get_books`](#64-get-get_books)
    *   [`POST /select_book`](#65-post-select_book)

## 1. Project Overview

This project is a sophisticated, web-based application designed for extracting text from Urdu PDF documents, creating a searchable knowledge base, and enabling users to ask questions about the content in natural language. The system leverages a powerful combination of high-resolution Optical Character Recognition (OCR) for Urdu text and a Retrieval-Augmented Generation (RAG) system powered by large language models (LLMs).

### Key Features

*   **High-Resolution Urdu OCR:** The system incorporates a custom-trained deep learning model for accurately recognizing and transcribing Urdu text from scanned documents and PDFs.
*   **Multilingual RAG System:** The RAG system, built with LangChain and OpenAI, supports queries in Urdu, Roman Urdu, and English, making it flexible and accessible to a wide range of users.
*   **Web-Based Interface:** A user-friendly web interface, built with Flask, allows users to easily upload PDFs, manage their document library, and interact with the chat-based query system.
*   **Memory Management:** The application is designed to handle large PDF files efficiently, with features like batch processing and dynamic resource allocation.
*   **ReAct Agent:** For complex queries, the system utilizes a ReAct (Reasoning and Acting) agent to break down questions, search for information, and synthesize comprehensive answers.

## 2. System Architecture

The application is built on a modular architecture that separates concerns and allows for scalability and maintainability. The main components of the system are:

*   **Frontend:** A web-based interface that allows users to interact with the system.
*   **Flask Backend:** A Python-based web server that handles user requests, manages the business logic, and orchestrates the other components.
*   **OCR Engine:** A set of modules responsible for processing PDFs, detecting text, and recognizing Urdu characters.
*   **RAG System:** A sophisticated system that indexes the extracted text, retrieves relevant information, and generates natural language responses.

### High-Level Architecture Diagram

```mermaid
graph TD
    A[User] -- Interacts with --> B(Frontend);
    B -- HTTP Requests --> C{Flask Backend};
    C -- Manages --> D[OCR Engine];
    C -- Manages --> E[RAG System];
    D -- Extracts Text from --> F[PDF Documents];
    E -- Indexes & Retrieves Text --> G[Vector Store];
    E -- Generates Responses --> H[OpenAI LLM];
    C -- Sends Responses --> B;
```

## 3. Component Deep Dive

This section provides a more detailed look at the individual components of the system and their roles.

### 3.1. `main.py` - The Flask Backend

This is the heart of the application, responsible for:

*   **Handling HTTP Requests:** It manages all incoming requests from the frontend, including file uploads, chat queries, and book management.
*   **Orchestrating Workflows:** It coordinates the OCR and RAG processes, ensuring that they are executed in the correct order.
*   **Managing the Book Library:** It keeps track of the uploaded books, their associated RAG systems, and their vector stores.

### 3.2. `model.py` - The OCR Recognition Model

This module defines the deep learning model used for text recognition.

*   **Architecture:** It's a CRNN-style model with a UNet-based feature extractor and Bi-LSTMs for sequence modeling.
*   **Temporal Dropout:** It uses a unique temporal dropout mechanism to improve the model's robustness.

#### Class Diagram for `Model`

```mermaid
classDiagram
    class Model {
        +FeatureExtraction
        +AdaptiveAvgPool
        +dropout1
        +dropout2
        +dropout3
        +dropout4
        +dropout5
        +SequenceModeling
        +Prediction
        +forward(input, text, is_train)
    }
```

### 3.3. `read.py` - Text Recognition

This module contains the logic for processing images and recognizing text using the OCR model.

*   **Image Preprocessing:** It handles the necessary image transformations, such as resizing, grayscale conversion, and normalization.
*   **Text Recognition:** It takes a cropped image of a line of text and returns the recognized text.

### 3.4. `utils.py` - Utility Functions

This module provides utility classes and functions used by the OCR engine.

*   **`CTCLabelConverter`:** A class for converting between text labels and the numerical indices required by the CTC loss function.
*   **`NormalizePAD`:** A transform for normalizing and padding images to a fixed size.

### 3.5. RAG System (in `main.py`)

The RAG system is implemented as a set of classes within `main.py`.

*   **`MultilingualRAG`:** The base class for the RAG system, responsible for loading documents, creating a vector store, and answering queries.
*   **`EnhancedRAGWithAgent`:** A subclass of `MultilingualRAG` that adds a ReAct agent for handling complex queries.

#### Class Diagram for RAG System

```mermaid
classDiagram
    class MultilingualRAG {
        +openai_api_key
        +data_file
        +book_id
        +embeddings
        +llm
        +vector_store
        +load_and_chunk_documents()
        +create_vector_store()
        +answer_query(query)
    }

    class EnhancedRAGWithAgent {
        +agent
        +_initialize_agent()
        +answer_with_agent(query)
    }

    EnhancedRAGWithAgent --|> MultilingualRAG
```

## 4. Workflows and Sequence Diagrams

This section illustrates the key workflows of the application using sequence diagrams.

### 4.1. PDF Upload and Ingestion

This diagram shows the sequence of events that occur when a user uploads a PDF file.

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant Backend
    participant OCR Engine
    participant RAG System

    User->>Frontend: Uploads PDF
    Frontend->>Backend: POST /upload_and_ingest
    Backend->>OCR Engine: Process PDF
    OCR Engine-->>Backend: Extracted Text
    Backend->>RAG System: Create Vector Store
    RAG System-->>Backend: Vector Store Created
    Backend-->>Frontend: Success Response
    Frontend-->>User: Display Success Message
```

### 4.2. Chat Query

This diagram shows how a user's chat query is processed by the system.

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant Backend
    participant RAG System
    participant OpenAI LLM

    User->>Frontend: Submits Query
    Frontend->>Backend: POST /chat
    Backend->>RAG System: Answer Query
    RAG System->>RAG System: Retrieve Relevant Documents
    RAG System->>OpenAI LLM: Generate Response
    OpenAI LLM-->>RAG System: Response
    RAG System-->>Backend: Answer
    Backend-->>Frontend: Stream Response
    Frontend-->>User: Display Response
```

## 5. Setup and Installation

This section provides instructions for setting up the project and running the application.

### 5.1. Prerequisites

*   Python 3.8 or higher
*   An OpenAI API key

### 5.2. Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up your environment variables:**
    *   Create a `.env` file in the root of the project.
    *   Add your OpenAI API key to the `.env` file:
        ```
        OPENAI_API_KEY="your_openai_api_key"
        ```

### 5.3. Running the Application

1.  **Start the Flask server:**
    ```bash
    python main.py
    ```

2.  **Access the application:**
    *   Open your web browser and navigate to `http://127.0.0.1:5001`.

## 6. API Reference

This section provides a reference for the Flask API endpoints.

### 6.1. `POST /upload_and_ingest`

*   **Description:** Uploads a PDF file, processes it with the OCR engine, and ingests the text into the RAG system.
*   **Request:** `multipart/form-data` with the following fields:
    *   `pdf_file`: The PDF file to upload.
    *   `start_page`: The starting page for OCR processing.
    *   `end_page`: The ending page for OCR processing.
*   **Response:**
    *   **Success (200):**
        ```json
        {
            "success": true,
            "message": "Book successfully uploaded and ingested: <book_name>",
            "book_id": "<book_id>",
            "book_name": "<book_name>",
            "total_books": <total_books>
        }
        ```
    *   **Error (4xx/5xx):**
        ```json
        {
            "error": "<error_message>"
        }
        ```

### 6.2. `POST /chat`

*   **Description:** Handles a chat query from the user and returns a response from the RAG system.
*   **Request:** `application/json` with the following fields:
    *   `query`: The user's query.
    *   `book_id`: The ID of the book to query.
    *   `use_agent`: A boolean indicating whether to use the ReAct agent.
*   **Response:**
    *   **Success (200):**
        ```json
        {
            "success": true,
            "response": "<llm_response>",
            "book_name": "<book_name>"
        }
        ```
    *   **Error (4xx/5xx):**
        ```json
        {
            "error": "<error_message>"
        }
        ```

### 6.3. `POST /chat_stream`

*   **Description:** Handles a chat query and streams the response back to the client.
*   **Request:** `application/json` with the same fields as `/chat`.
*   **Response:** A stream of server-sent events.

### 6.4. `GET /get_books`

*   **Description:** Returns a list of all the books in the library.
*   **Response:**
    ```json
    {
        "success": true,
        "books": [
            {
                "id": "<book_id>",
                "name": "<book_name>",
                "filename": "<filename>",
                "created_at": <timestamp>
            }
        ],
        "total_books": <total_books>
    }
    ```

### 6.5. `POST /select_book`

*   **Description:** Selects a book for the chat session.
*   **Request:** `application/json` with the following field:
    *   `book_id`: The ID of the book to select.
*   **Response:**
    ```json
    {
        "success": true,
        "message": "Selected book: <book_name>",
        "book_name": "<book_name>"
    }
    ```
