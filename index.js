// PDF ko load karo
import {PDFLoader} from "@langchain/community/document_loaders/fs/pdf";

// chunks me divide karne ke liye
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// vector me convert karne ke liye
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";

import dotenv from 'dotenv';
dotenv.config();

// Pinecone ko use karne ke liye
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from "@langchain/pinecone";
import readlineSync from 'readline-sync';
import { GoogleGenAI } from "@google/genai";


const ai = new GoogleGenAI({});
const History = [];


async function transformQuery(question){

History.push({
    role:'user',
    parts:[{text:question}]
    })  

const response = await ai.models.generateContent({
    model: "gemini-2.0-flash",
    contents: History,
    config: {
      systemInstruction: `You are a query rewriting expert. Based on the provided chat history, rephrase the "Follow Up user Question" into a complete, standalone question that can be understood without the chat history.
    Only output the rewritten question and nothing else.
      `,
    },
 });
 
 History.pop()
 
 return response.text;
 
}


async function chatting(question) {

    const queries = await transformQuery(question);

    // convert this question into vector
    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: 'text-embedding-004',
    });

    const queryVector = await embeddings.embedQuery(queries);


    // making connection with pinecone
    const pinecone = new Pinecone();
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

    const searchResults = await pineconeIndex.query({
        topK: 10,
        vector: queryVector,
        includeMetadata: true,
    });

    // console.log("Search results: ", searchResults);


    // creating context for LLM
    const context = searchResults.matches.map(match => match.metadata.text).join("\n\n---\n\n");


    // giving context to LLM: Gemini
    History.push({
        role: 'user',
        parts: [{text:queries}]
    })

    const response = await ai.models.generateContent({
        model: 'gemini-2.0-flash',
        contents: History,
        config: {
            systemInstruction: `You have to behave like a Data Structure and ALgorithm Expert.
            You will be given a contezt of relevant information and a user question.
            Your task is to answer the user's question based ONLY on the provided context.
            If the answer is not in the context, you musy say "I could not find the answer in the provided document."
            Keep your answers clear, concise and educational.
            
            Context: ${context}`,
        },
    });


    History.push({
        role: 'model',
        parts: [{text: response.text}]
    })

    console.log("\n");
    console.log(response.text);

}


async function main() {
    const userProblem = readlineSync.question("Enter your problem: ");
    await chatting(userProblem);
    main();
}

main();


// indexing kar rahe hai
async function indexDocument() {

    const PDF_PATH = "./DSA_SHEET_RAG.pdf";
    const pdfLoader = new PDFLoader(PDF_PATH);
    const rawDocs = await pdfLoader.load();
    // console.log(rawDocs.length, "raw docs loaded");
    console.log("PDF loaded successfully");


    // Chunking kar rahe hai
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });
    const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
    // console.log(chunkedDocs, chunkedDocs.length, "chunk docs created");
    console.log("Chunking completed successfully");



    // vector me convert kar rahe hai
    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: "text-embedding-004",
    });

    console.log("Embedding model configured successfully");


    // Database ko configure kar rahe hai
    // Initialize pinecone command
    const pinecone = new Pinecone({
        apiKey: process.env.PINECONE_API_KEY,
    });
    const pineconeIndex = pinecone.index(process.env.PINECONE_INDEX_NAME);

    console.log("Pinecone configured successfully");


    // langchain (chunking, embeddings, database).. langchain in sab ko ek step me use karega
    await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
        pineconeIndex,
        maxConcurrency: 5,     //ek baar me 5 vector ko process karega
    });

    console.log("Data stored in Pinecone successfully");

}

indexDocument();