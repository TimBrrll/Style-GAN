import React, { useEffect, useState } from 'react';
import axios from "axios";
import "./SideBar.css";


const Sidebar: React.FC = () => {
    const [selectedFilePath, setSelectedFilePath] = useState('');
    const [categories, setCategories] = useState([]);

    useEffect(() => {
        axios.get('http://127.0.0.1:3000/weight_options')
            .then(response => {
                setCategories(response.data.weight_options);
            })
            .catch(error => {
                console.error('Error fetching categories:', error);
            });
    }, []);


    const handleCategoryClick = (category) => {
        const filePath = `../monet_generator_weights/${category}`;
        setSelectedFilePath(filePath);
        console.log('Selected File Path:', filePath);
    };

    return (
        <div className="sm:w-60 w-full text-center bg-gray-300">
            <ul>
                {categories.map((category, index) => (
                    <li key={index} onClick={() => handleCategoryClick(category)} className="hover:bg-gray-200">
                        {category}
                    </li>
                ))}
            </ul>
        </div>


        // <div className="sidebar">
        //     <ul>
        //         {categories.map((category, index) => (
        //             <li key={index} onClick={() => handleCategoryClick(category)}>
        //                 {category}
        //             </li>
        //         ))}
        //     </ul>
        // </div>
    );
};

export default Sidebar;