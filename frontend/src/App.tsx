import React, { useState } from 'react';
import Header from './components/Header.tsx';
import Footer from './components/Footer.tsx';
import ImageUploader from './components/ImageUpload.tsx';
import Sidebar from './components/SideBar.tsx';
import { Weight } from './types.ts';


const App: React.FC = () => {
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [alteredImage, setAlteredImage] = useState<string | null>(null);
  const [selectedWeight, setSelectedWeight] = useState<Weight | undefined>(undefined);

  const handleImageUpload = async (file: File) => {
    // Implement the logic to upload the image using your API
    // Update uploadedImage state with the uploaded image URL
    const uploadedImageUrl = await uploadImage(file);
    setUploadedImage(uploadedImageUrl);

    // Call your Cycle GAN API to get the altered image URL
    //const alteredImageUrl = await callCycleGANAPI(uploadedImageUrl);
    //setAlteredImage(alteredImageUrl);
  };


  const uploadImage = async (file: File): Promise<string> => {
    // Your image upload logic
  };


  return (
    <div className="flex flex-col min-h-screen w-full ">
      <Header />
      <div className="flex flex-1">
        <Sidebar selectedWeight={selectedWeight} setSelectedWeight={setSelectedWeight} />
        <div className="flex-1">
          <ImageUploader onImageUpload={handleImageUpload} onAlteredImageReceived={setAlteredImage} selectedWeight={selectedWeight} />
        </div>
      </div>
      <Footer />
    </div>
  );
};


export default App;
