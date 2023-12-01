import React, { useEffect, useState } from 'react';
import axios from "axios";
import "./SideBar.css";
import { Weight } from '../types';


type SideBarProps = {
    setSelectedWeight: (weight: Weight) => void,
    selectedWeight: Weight | undefined
}

const Sidebar: React.FC<SideBarProps> = ({ setSelectedWeight, selectedWeight }) => {

    const [weights, setWeights] = useState<Weight[]>([]);

    useEffect(() => {
        axios.get('http://127.0.0.1:3000/weight_options')
            .then(response => {
                const weightFiles: string[] = response.data.weight_options
                const weights: Weight[] = weightFiles.map((weightFile) => ({ path: `./monet_generator_weights/PyTorch/${weightFile}`, label: weightFile }))
                setWeights(weights);
            })
            .catch(error => {
                console.error('Error fetching weights:', error);
            });
    }, []);


    return (
        <div className="sm:w-60 w-full text-center bg-gray-300">
            <ul>
                {weights.map((weight, index) => (
                    <li key={index} onClick={() => setSelectedWeight(weight)} className={`hover:bg-gray-200 ${selectedWeight?.path === weight.path ? 'border border-red-500' : ''}`}>
                        {weight.label}
                    </li>
                ))}
            </ul>
        </div >
    );
};

export default Sidebar;