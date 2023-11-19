import React, { ChangeEvent, useState, useEffect } from 'react';
import './ImageUpload.css'; // Import the CSS file

interface ImageUploaderProps {
    onImageUpload: (file: File) => void;
    onAlteredImageReceived: (imageUrl: string) => void;
}

const ImageUploader: React.FC<ImageUploaderProps> = ({ onImageUpload, onAlteredImageReceived }) => {
    const [selectedFile, setSelectedFile] = useState<File | null>(null);
    const [resizedImage, setResizedImage] = useState<string | null>(null);
    const [alteredImage, setAlteredImage] = useState<string | null>(null);

    const decodeBase64Image = (base64String: string): string => {
        const decodedString = atob(base64String);
        const uint8Array = new Uint8Array(decodedString.length);

        for (let i = 0; i < decodedString.length; i++) {
            uint8Array[i] = decodedString.charCodeAt(i);
        }

        const blob = new Blob([uint8Array], { type: 'image/png' }); // Change the 'image/png' type based on the image type returned by your API

        return URL.createObjectURL(blob);
    };

    const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        if (file) {
            setSelectedFile(file);

            try {
                const base64Image = await encodeImageToBase64(file);
                onImageUpload(file);
                const alteredImageUrl = await callCycleGANAPI(base64Image);
                const decodedAlteredImage = decodeBase64Image(alteredImageUrl);
                setAlteredImage(decodedAlteredImage);
                onAlteredImageReceived(decodedAlteredImage); // Pass the altered image URL to the parent component
                setAlteredImage(decodedAlteredImage); // Set the altered image URL in state
                resizeAlteredImage(decodedAlteredImage);
            } catch (error) {
                console.error('Error handling image:', error);
            }
        }
    };

    const encodeImageToBase64 = (file: File): Promise<string> => {
        return new Promise<string>((resolve, reject) => {
            const reader = new FileReader();

            reader.onload = () => {
                if (reader.result && typeof reader.result === 'string') {
                    const base64String = reader.result.split(',')[1];
                    resolve(base64String);
                } else {
                    reject(new Error('Failed to convert image to base64.'));
                }
            };

            reader.onerror = () => {
                reject(new Error('Error reading the image.'));
            };

            reader.readAsDataURL(file);
        });
    };

    const callCycleGANAPI = async (base64Image: string): Promise<string> => {
        try {
            const response = await fetch("http://127.0.0.1:3000/process_image", {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },

                body: JSON.stringify({ "image": base64Image }), // Send the base64 encoded image to the backend
            });

            if (!response.ok) {
                throw new Error('Failed to fetch altered image from the API.');
            }

            const responseData = await response.json();
            const alteredBase64Image = responseData.generated_image; // Replace with the actual key from the API response
            return alteredBase64Image;
        } catch (error) {
            console.error('Error calling CycleGAN API:', error);
            throw new Error('Error calling CycleGAN API.');
        }
    };

    const resizeImage = (file: File) => {
        const reader = new FileReader();

        reader.onload = (e: any) => {
            const img = new Image();
            img.src = e.target.result;

            img.onload = () => {
                const canvas = document.createElement('canvas');
                const maxWidth = 800;
                const maxHeight = 800;

                let width = img.width;
                let height = img.height;

                const scaleFactor = Math.min(maxWidth / width, maxHeight / height);

                width *= scaleFactor;
                height *= scaleFactor;

                canvas.width = width;
                canvas.height = height;

                const ctx = canvas.getContext('2d');
                if (ctx) {
                    ctx.drawImage(img, 0, 0, width, height);

                    const resizedDataURL = canvas.toDataURL(file.type);
                    setResizedImage(resizedDataURL);
                }
            };
        };

        reader.readAsDataURL(file);
    };

    const resizeAlteredImage = (imageUrl: string) => {
        const img = new Image();
        img.onload = () => {
            const maxWidth = 800; // Adjust as needed
            const maxHeight = 800; // Adjust as needed

            let width = img.width;
            let height = img.height;

            const scaleFactor = Math.min(maxWidth / width, maxHeight / height);

            const canvas = document.createElement('canvas');
            width *= scaleFactor;
            height *= scaleFactor;

            canvas.width = width;
            canvas.height = height;


            const ctx = canvas.getContext('2d');
            if (ctx) {
                ctx.drawImage(img, 0, 0, width, height);
                const resizedDataURL = canvas.toDataURL();
                setAlteredImage(resizedDataURL);
            }
        };
        img.src = imageUrl;
    };


    useEffect(() => {
        if (selectedFile !== null) {
            resizeImage(selectedFile);
        }
    }, [selectedFile]);

    return (
        <div className="image-container">
            <h2>Upload Image</h2>
            <input type="file" accept="image/*" onChange={handleFileChange} />
            {resizedImage && <img src={resizedImage} alt="Resized" />}
            {alteredImage && <img src={alteredImage} alt="Altered" />} {/* Display the altered image */}
        </div>
    );
};

export default ImageUploader;
