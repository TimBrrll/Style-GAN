import React, { ChangeEvent, useState, useEffect } from 'react';
import './ImageUpload.css'; // Import the CSS file


interface ImageUploaderProps {
    onImageUpload: (file: File) => void;
}

const ImageUploader: React.FC<ImageUploaderProps> = ({ onImageUpload }) => {
    const [selectedFile, setSelectedFile] = useState<File | null>(null);
    const [resizedImage, setResizedImage] = useState<string | null>(null);

    const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        if (file) {
            setSelectedFile(file);
            resizeImage(file);
            onImageUpload(file);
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
        </div>
    );
};

export default ImageUploader;
