import React, { ChangeEvent, useState, useEffect } from 'react';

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
                const maxWidth = 600; // Set your desired maximum width
                const maxHeight = 600; // Set your desired maximum height

                let width = img.width;
                let height = img.height;

                // Calculate new dimensions while maintaining aspect ratio
                if (width > height) {
                    if (width > maxWidth) {
                        height *= maxWidth / width;
                        width = maxWidth;
                    }
                } else {
                    if (height > maxHeight) {
                        width *= maxHeight / height;
                        height = maxHeight;
                    }
                }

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
